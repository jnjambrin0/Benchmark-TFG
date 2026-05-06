"""Baseline GATv2 para clasificación de nodos-flow en grafos bipartitos host-flow."""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATv2Conv, GraphNorm
from torch_geometric.utils import add_self_loops, remove_self_loops

if TYPE_CHECKING:
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)

__all__ = ["GATv2FlowClassifier"]


class GATv2FlowClassifier(nn.Module):
    """Baseline GATv2 euclídeo para clasificar nodos-flow.

    Proyecciones separadas para flow y host, encoder GATv2 con ``GraphNorm`` y
    cabeza clasificadora aplicada solo a los nodos flow (devuelve logits).
    """

    def __init__(
        self,
        flow_feat_dim: int,
        hidden_dim: int,
        heads: int,
        num_layers: int,
        out_dim: int,
        host_feat_dim: int = 1,
        dropout: float = 0.3,
        *,
        concat: bool = False,
        classifier_hidden_dim: int | None = None,
        attention_dropout: float | None = None,
        edge_attr_dim: int = 2,
        activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()

        if flow_feat_dim <= 0:
            raise ValueError(f"flow_feat_dim debe ser > 0, recibido {flow_feat_dim}")
        if host_feat_dim <= 0:
            raise ValueError(f"host_feat_dim debe ser > 0, recibido {host_feat_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim debe ser > 0, recibido {hidden_dim}")
        if heads <= 0:
            raise ValueError(f"heads debe ser > 0, recibido {heads}")
        if num_layers < 1:
            raise ValueError(f"num_layers debe ser >= 1, recibido {num_layers}")
        if out_dim <= 0:
            raise ValueError(f"out_dim debe ser > 0, recibido {out_dim}")
        if not isinstance(concat, bool):
            raise ValueError(f"concat debe ser bool, recibido {type(concat).__name__}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout debe estar en [0.0, 1.0), recibido {dropout}")

        resolved_attention_dropout = (
            dropout if attention_dropout is None else attention_dropout
        )
        if not (0.0 <= resolved_attention_dropout < 1.0):
            raise ValueError(
                "attention_dropout debe estar en [0.0, 1.0), "
                f"recibido {resolved_attention_dropout}"
            )
        if edge_attr_dim <= 0:
            raise ValueError(f"edge_attr_dim debe ser > 0, recibido {edge_attr_dim}")

        if classifier_hidden_dim is None:
            classifier_hidden_dim = max(hidden_dim // 2, 1)
        if classifier_hidden_dim <= 0:
            raise ValueError(
                "classifier_hidden_dim debe ser > 0, "
                f"recibido {classifier_hidden_dim}"
            )

        self.hidden_dim = hidden_dim
        self.heads = heads
        self.host_feat_dim = host_feat_dim
        self.concat = concat
        self.classifier_hidden_dim = classifier_hidden_dim
        self.attention_dropout = resolved_attention_dropout
        self.edge_attr_dim = edge_attr_dim
        self.effective_hidden_dim = hidden_dim * heads if concat else hidden_dim
        self.normalization = "GraphNorm"
        self.feature_dropout = nn.Dropout(dropout)
        self.self_loop_fill_value = 0.0
        self.activation_checkpointing = activation_checkpointing

        self.proj_flow = nn.Linear(flow_feat_dim, hidden_dim)
        self.proj_host = nn.Linear(host_feat_dim, hidden_dim)

        supports_native_residual = (
            "residual" in inspect.signature(GATv2Conv.__init__).parameters
        )
        self._manual_residual_layers: list[bool] = []
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        in_channels = hidden_dim
        conv_kwargs = {
            "heads": heads,
            "concat": concat,
            "dropout": self.attention_dropout,
            "edge_dim": edge_attr_dim,
            "fill_value": self.self_loop_fill_value,
            "add_self_loops": False,
        }
        if supports_native_residual:
            conv_kwargs["residual"] = True

        for _ in range(num_layers):
            self.convs.append(GATv2Conv(in_channels, hidden_dim, **conv_kwargs))
            self.norms.append(GraphNorm(self.effective_hidden_dim))
            self._manual_residual_layers.append(
                not supports_native_residual and in_channels == self.effective_hidden_dim
            )
            in_channels = self.effective_hidden_dim

        if supports_native_residual:
            self.residual_mode = "pyg_native"
        elif any(self._manual_residual_layers):
            self.residual_mode = "manual_safe"
        else:
            self.residual_mode = "disabled"

        self.classifier = nn.Sequential(
            nn.Linear(self.effective_hidden_dim, classifier_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden_dim, out_dim),
        )

        logger.info(
            "GATv2FlowClassifier creado: flow_feat=%d, host_feat=%d, hidden=%d, "
            "heads=%d, layers=%d, out=%d, concat=%s, effective_hidden=%d, "
            "dropout=%.2f, attention_dropout=%.2f, residual=%s, norm=%s, "
            "edge_attr_dim=%d",
            flow_feat_dim,
            host_feat_dim,
            hidden_dim,
            heads,
            num_layers,
            out_dim,
            concat,
            self.effective_hidden_dim,
            dropout,
            self.attention_dropout,
            self.residual_mode,
            self.normalization,
            edge_attr_dim,
        )

    def _resolve_batch_vector(self, data: "Data") -> torch.Tensor:
        """Vector de asignación grafo→batch usado por GraphNorm."""
        batch = getattr(data, "batch", None)
        if batch is None:
            return torch.zeros(
                data.x.size(0),
                dtype=torch.long,
                device=data.x.device,
            )
        if not isinstance(batch, torch.Tensor):
            raise ValueError(
                f"data.batch debe ser un tensor cuando está presente, recibido {type(batch).__name__}"
            )
        if batch.ndim != 1 or batch.shape[0] != data.x.size(0):
            raise ValueError(
                "data.batch debe tener shape [num_nodes], "
                f"recibido {tuple(batch.shape)} para {data.x.size(0)} nodos"
            )
        return batch

    def _validate_edge_attr(self, data: "Data") -> torch.Tensor:
        edge_attr = getattr(data, "edge_attr", None)
        if edge_attr is None:
            raise ValueError("GATv2FlowClassifier requiere data.edge_attr con la semántica de aristas")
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
        return edge_attr.to(dtype=data.x.dtype)

    def _resolve_encoder_edges(
        self,
        data: "Data",
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        edge_index = data.edge_index
        if bool(getattr(data, "precomputed_self_loops", False)):
            return edge_index, edge_attr

        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
        edge_index, edge_attr = add_self_loops(
            edge_index,
            edge_attr,
            fill_value=self.self_loop_fill_value,
            num_nodes=data.x.size(0),
        )
        return edge_index, edge_attr

    def forward(self, data: "Data") -> torch.Tensor:
        flow_mask = data.flow_mask
        host_mask = ~flow_mask
        edge_attr = self._validate_edge_attr(data)
        edge_index, edge_attr = self._resolve_encoder_edges(data, edge_attr)
        batch = self._resolve_batch_vector(data)

        h = torch.zeros(
            data.x.size(0),
            self.hidden_dim,
            device=data.x.device,
            dtype=data.x.dtype,
        )
        h[host_mask] = self.proj_host(data.x[host_mask, :self.host_feat_dim])
        h[flow_mask] = self.proj_flow(data.x[flow_mask])

        for layer_idx, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            def _encoder_block(
                h_in: torch.Tensor,
                edge_index_in: torch.Tensor,
                edge_attr_in: torch.Tensor,
                batch_in: torch.Tensor,
            ) -> torch.Tensor:
                residual_input = h_in
                h_out = conv(h_in, edge_index_in, edge_attr=edge_attr_in)
                if self.residual_mode == "manual_safe" and self._manual_residual_layers[layer_idx]:
                    h_out = h_out + residual_input
                h_out = norm(h_out, batch_in)
                h_out = F.elu(h_out)
                return self.feature_dropout(h_out)

            if self.activation_checkpointing and self.training:
                h = checkpoint(
                    _encoder_block,
                    h,
                    edge_index,
                    edge_attr,
                    batch,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            else:
                h = _encoder_block(h, edge_index, edge_attr, batch)

        flow_h = h[flow_mask]
        return self.classifier(flow_h)
