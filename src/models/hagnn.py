"""Baseline de atención hiperbólica para clasificación de nodos-flow."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.utils import add_remaining_self_loops

from src.hyperbolic.layers import HyperbolicAttentionConv
from src.hyperbolic.manifolds import LorentzManifold
from src.hyperbolic.utils import clamp_norm

if TYPE_CHECKING:
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)

__all__ = ["HAGNNBaseline", "HAGNN"]


class HAGNNBaseline(nn.Module):
    """Baseline hiperbólico oficial del proyecto.

    Pipeline: proyecciones euclídeas separadas (flow/host) → entrada al manifold
    de Lorentz vía ``expmap0`` → N capas de atención hiperbólica con curvatura
    aprendible y estabilización en el espacio tangente → cabeza euclídea sobre
    los nodos flow (logits). No pretende reproducir fielmente el HA-GNN original.
    """

    def __init__(
        self,
        flow_feat_dim: int,
        hidden_dim: int,
        num_layers: int,
        out_dim: int,
        host_feat_dim: int = 1,
        classifier_hidden_dim: int | None = None,
        dropout: float = 0.3,
        attention_dropout: float = 0.0,
        edge_attr_dim: int = 0,
        tangent_norm: str | None = "LayerNorm",
        tangent_norm_eps: float = 1e-5,
        tangent_max_norm: float = 15.0,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        if flow_feat_dim <= 0:
            raise ValueError(f"flow_feat_dim debe ser > 0, recibido {flow_feat_dim}")
        if host_feat_dim <= 0:
            raise ValueError(f"host_feat_dim debe ser > 0, recibido {host_feat_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim debe ser > 0, recibido {hidden_dim}")
        if num_layers < 1:
            raise ValueError(f"num_layers debe ser >= 1, recibido {num_layers}")
        if out_dim <= 0:
            raise ValueError(f"out_dim debe ser > 0, recibido {out_dim}")
        if classifier_hidden_dim is None:
            classifier_hidden_dim = max(hidden_dim // 2, 1)
        if classifier_hidden_dim <= 0:
            raise ValueError(
                "classifier_hidden_dim debe ser > 0, "
                f"recibido {classifier_hidden_dim}"
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout debe estar en [0.0, 1.0), recibido {dropout}")
        if not (0.0 <= attention_dropout < 1.0):
            raise ValueError(
                "attention_dropout debe estar en [0.0, 1.0), "
                f"recibido {attention_dropout}"
            )
        if edge_attr_dim <= 0:
            raise ValueError(
                "HAGNNBaseline requiere edge_attr_dim > 0 según el contrato "
                f"oficial del benchmark, recibido {edge_attr_dim}"
            )
        if tangent_norm not in {None, "LayerNorm"}:
            raise ValueError(
                "tangent_norm debe ser None o 'LayerNorm', "
                f"recibido {tangent_norm!r}"
            )
        if tangent_norm_eps <= 0.0:
            raise ValueError(
                f"tangent_norm_eps debe ser > 0, recibido {tangent_norm_eps}"
            )
        if tangent_max_norm <= 0.0:
            raise ValueError(
                f"tangent_max_norm debe ser > 0, recibido {tangent_max_norm}"
            )

        self.hidden_dim = hidden_dim
        self.host_feat_dim = host_feat_dim
        self.classifier_hidden_dim = classifier_hidden_dim
        self.attention_dropout = attention_dropout
        self.edge_attr_dim = edge_attr_dim
        self.tangent_norm = tangent_norm
        self.tangent_norm_eps = tangent_norm_eps
        self.tangent_max_norm = tangent_max_norm
        self.activation_checkpointing = activation_checkpointing
        self.residual_mode = "self_loops_plus_tangent_residual"
        self.self_loop_mode = "precomputed_or_add_remaining_self_loops"

        self.manifold = LorentzManifold()
        self.encoder_dropout = nn.Dropout(dropout)

        self.proj_flow = nn.Linear(flow_feat_dim, hidden_dim)
        self.proj_host = nn.Linear(host_feat_dim, hidden_dim)

        self._raw_curvatures = nn.ParameterList([
            nn.Parameter(torch.tensor(1.0)) for _ in range(num_layers + 1)
        ])
        self.tangent_norms = nn.ModuleList([
            self._build_tangent_norm() for _ in range(num_layers)
        ])

        self.convs = nn.ModuleList([
            HyperbolicAttentionConv(
                hidden_dim,
                hidden_dim,
                self.manifold,
                attention_dropout=attention_dropout,
                edge_attr_dim=edge_attr_dim,
            )
            for _ in range(num_layers)
        ])
        self.output_tangent_norm = self._build_tangent_norm()

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, out_dim),
        )

        logger.info(
            "%s creado: flow_feat=%d, host_feat=%d, hidden=%d, layers=%d, "
            "classifier_hidden=%d, out=%d, dropout=%.2f, attention_dropout=%.2f, "
            "edge_attr_dim=%d, tangent_norm=%s, tangent_max_norm=%.2f",
            self.__class__.__name__,
            flow_feat_dim,
            host_feat_dim,
            hidden_dim,
            num_layers,
            classifier_hidden_dim,
            out_dim,
            dropout,
            attention_dropout,
            edge_attr_dim,
            tangent_norm,
            tangent_max_norm,
        )

    def _build_tangent_norm(self) -> nn.Module:
        if self.tangent_norm == "LayerNorm":
            return nn.LayerNorm(self.hidden_dim, eps=self.tangent_norm_eps)
        return nn.Identity()

    def _positive_curvature(self, index: int) -> torch.Tensor:
        return F.softplus(self._raw_curvatures[index])

    @staticmethod
    def _ensure_finite(name: str, tensor: torch.Tensor) -> None:
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"HAGNNBaseline produjo {name} no finito")

    def _stabilize_hyperbolic_layer(
        self,
        h_manifold: torch.Tensor,
        k: torch.Tensor,
        layer_index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalización tangente, activación y clipping por capa."""
        h_tangent = self.manifold.logmap0(h_manifold, k)
        spatial = h_tangent[..., 1:]
        spatial = self.tangent_norms[layer_index](spatial)
        spatial = F.elu(spatial)
        spatial = self.encoder_dropout(spatial)
        spatial = clamp_norm(spatial, max_norm=self.tangent_max_norm)
        self._ensure_finite("activaciones tangentes estabilizadas", spatial)

        time_zeros = torch.zeros(
            spatial.size(0),
            1,
            device=spatial.device,
            dtype=spatial.dtype,
        )
        stabilized_tangent = torch.cat([time_zeros, spatial], dim=-1)
        stabilized = self.manifold.expmap0(stabilized_tangent, k)
        stabilized = self.manifold.projx(stabilized, k)
        self._ensure_finite("activaciones de manifold estabilizadas", stabilized)
        return stabilized, spatial

    def _validate_edge_attr(self, data: Data) -> torch.Tensor:
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is None:
            raise ValueError(
                "HAGNNBaseline requiere data.edge_attr según el contrato "
                "oficial del benchmark"
            )
        if edge_attr.ndim != 2:
            raise ValueError(
                f"data.edge_attr debe ser rank-2, recibido shape {tuple(edge_attr.shape)}"
            )
        expected_shape = (data.edge_index.shape[1], self.edge_attr_dim)
        if tuple(edge_attr.shape) != expected_shape:
            raise ValueError(
                "data.edge_attr debe coincidir con edge_index y edge_attr_dim, "
                f"esperado {expected_shape}, recibido {tuple(edge_attr.shape)}"
            )
        edge_attr = edge_attr.to(dtype=data.x.dtype)
        self._ensure_finite("edge_attr", edge_attr)
        return edge_attr

    def _resolve_encoder_edges(
        self,
        data: Data,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index = data.edge_index
        if bool(getattr(data, "precomputed_self_loops", False)):
            return edge_index, edge_attr

        edge_index, edge_attr = add_remaining_self_loops(
            edge_index,
            edge_attr=edge_attr,
            fill_value=0.0,
            num_nodes=data.x.size(0),
        )
        return edge_index, edge_attr

    def _encode(
        self,
        data: Data,
        *,
        collect_debug: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Codifica las features del grafo a embeddings sobre el manifold."""
        flow_mask = data.flow_mask
        host_mask = ~flow_mask
        debug_embeddings: dict[str, torch.Tensor] = {}

        h = torch.zeros(
            data.x.size(0),
            self.hidden_dim,
            device=data.x.device,
            dtype=data.x.dtype,
        )
        h[host_mask] = self.proj_host(data.x[host_mask, :self.host_feat_dim])
        h[flow_mask] = self.proj_flow(data.x[flow_mask])
        self._ensure_finite("features euclídeas proyectadas", h)
        if collect_debug:
            debug_embeddings["pre_hyperbolic"] = h[flow_mask]

        time_zeros = torch.zeros(h.size(0), 1, device=h.device, dtype=h.dtype)
        v = torch.cat([time_zeros, h], dim=-1)
        k_entry = self._positive_curvature(0)
        h_manifold = self.manifold.expmap0(v, k_entry)
        h_manifold = self.manifold.projx(h_manifold, k_entry)
        self._ensure_finite("embeddings de entrada al manifold", h_manifold)

        edge_attr = self._validate_edge_attr(data)
        edge_index, edge_attr = self._resolve_encoder_edges(data, edge_attr)
        edge_index_has_self_loops = True

        for layer_index, conv in enumerate(self.convs):
            k_i = self._positive_curvature(layer_index + 1)

            def _encoder_block(
                h_manifold_in: torch.Tensor,
                edge_index_in: torch.Tensor,
                k_in: torch.Tensor,
            ) -> torch.Tensor:
                h_next = conv(
                    h_manifold_in,
                    edge_index_in,
                    k_in,
                    edge_attr=edge_attr,
                    edge_index_has_self_loops=edge_index_has_self_loops,
                )
                h_next, _ = self._stabilize_hyperbolic_layer(
                    h_next,
                    k_in,
                    layer_index,
                )
                return h_next

            if self.activation_checkpointing and self.training and not collect_debug:
                h_manifold = checkpoint(
                    _encoder_block,
                    h_manifold,
                    edge_index,
                    k_i,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
                spatial = torch.empty(0, self.hidden_dim, device=h_manifold.device, dtype=h_manifold.dtype)
            else:
                h_manifold = conv(
                    h_manifold,
                    edge_index,
                    k_i,
                    edge_attr=edge_attr,
                    edge_index_has_self_loops=edge_index_has_self_loops,
                )
                h_manifold, spatial = self._stabilize_hyperbolic_layer(
                    h_manifold,
                    k_i,
                    layer_index,
                )
            if collect_debug and layer_index == 0:
                debug_embeddings["after_layer1"] = spatial[flow_mask]
            if collect_debug and layer_index == len(self.convs) - 1:
                debug_embeddings["after_last_layer"] = spatial[flow_mask]

        if collect_debug:
            return h_manifold, debug_embeddings
        return h_manifold

    def forward(self, data: Data) -> torch.Tensor:
        h_manifold = self._encode(data)

        k_last = self._positive_curvature(-1)
        h_tangent = self.manifold.logmap0(h_manifold, k_last)
        h_euclidean = h_tangent[..., 1:]
        h_euclidean = self.output_tangent_norm(h_euclidean)
        self._ensure_finite("embeddings tangentes de salida", h_euclidean)

        flow_h = h_euclidean[data.flow_mask]
        logits = self.classifier(flow_h)
        self._ensure_finite("logits", logits)
        return logits

    def get_embeddings(self, data: Data) -> torch.Tensor:
        """Embeddings flow sobre el manifold (solo inferencia)."""
        with torch.no_grad():
            h_manifold = self._encode(data)
            embeddings = h_manifold[data.flow_mask]
            self._ensure_finite("embeddings flow", embeddings)
            return embeddings

    def get_debug_embeddings(self, data: Data) -> dict[str, torch.Tensor]:
        """Embeddings tangentes en puntos fijos para inspección."""
        with torch.no_grad():
            _, debug_embeddings = self._encode(data, collect_debug=True)
            for stage_name, embeddings in debug_embeddings.items():
                self._ensure_finite(f"debug embeddings {stage_name}", embeddings)
            return debug_embeddings

    def get_curvatures(self) -> list[float]:
        """Valores actuales de curvatura positiva (uno por capa más entrada)."""
        return [self._positive_curvature(index).item() for index in range(len(self._raw_curvatures))]

    def get_model_metadata(self) -> dict[str, Any]:
        """Metadata serializable para los artefactos del run."""
        return {
            "classifier_hidden_dim": self.classifier_hidden_dim,
            "attention_dropout": self.attention_dropout,
            "edge_attr_dim": self.edge_attr_dim,
            "tangent_norm": self.tangent_norm,
            "tangent_norm_eps": self.tangent_norm_eps,
            "tangent_max_norm": self.tangent_max_norm,
            "residual_mode": self.residual_mode,
            "self_loop_mode": self.self_loop_mode,
        }


HAGNN = HAGNNBaseline
