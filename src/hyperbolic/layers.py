"""Capas neuronales sobre el hiperboloide de Lorentz.

Las operaciones euclídeas se realizan en el espacio tangente del origen, usando
logmap0/expmap0 para alternar entre manifold y tangente.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.utils import add_remaining_self_loops, scatter, softmax

from src.hyperbolic.manifolds import LorentzManifold

__all__ = ["HyperbolicLinear", "HyperbolicAttentionConv"]


class HyperbolicLinear(nn.Module):
    """Capa lineal hiperbólica: logmap0 → Linear(parte espacial) → expmap0.

    ``in_features``/``out_features`` son las dimensiones espaciales; los tensores
    en Lorentz tienen +1 por la componente temporal. La curvatura ``k`` se
    pasa en ``forward`` y no se almacena internamente.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        manifold: LorentzManifold,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError(f"in_features debe ser positivo, recibido {in_features}")
        if out_features <= 0:
            raise ValueError(f"out_features debe ser positivo, recibido {out_features}")
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x: Tensor, k: Tensor) -> Tensor:
        tangent = self.manifold.logmap0(x, k)
        spatial = tangent[..., 1:]
        transformed = self.linear(spatial)
        time_zeros = torch.zeros(
            *transformed.shape[:-1], 1,
            dtype=transformed.dtype,
            device=transformed.device,
        )
        tangent_out = torch.cat([time_zeros, transformed], dim=-1)
        return self.manifold.expmap0(tangent_out, k)


class HyperbolicAttentionConv(nn.Module):
    """Convolución estilo GAT sobre el hiperboloide de Lorentz.

    Aplica ``HyperbolicLinear``, calcula atención sobre la parte espacial y
    agrega los mensajes en el espacio tangente preservando la propia identidad.
    El padre HAGNN gestiona la curvatura aprendible por capa.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        manifold: LorentzManifold,
        negative_slope: float = 0.2,
        attention_dropout: float = 0.0,
        edge_attr_dim: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0:
            raise ValueError(f"in_features debe ser positivo, recibido {in_features}")
        if out_features <= 0:
            raise ValueError(f"out_features debe ser positivo, recibido {out_features}")
        if not (0.0 <= attention_dropout < 1.0):
            raise ValueError(
                "attention_dropout debe estar en [0.0, 1.0), "
                f"recibido {attention_dropout}"
            )
        if edge_attr_dim <= 0:
            raise ValueError(
                "HyperbolicAttentionConv requiere edge_attr_dim > 0 según el "
                f"contrato oficial del benchmark, recibido {edge_attr_dim}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.manifold = manifold
        self.negative_slope = negative_slope
        self.attention_dropout = attention_dropout
        self.edge_attr_dim = edge_attr_dim

        self.linear = HyperbolicLinear(in_features, out_features, manifold, bias=bias)
        self.edge_proj = nn.Linear(edge_attr_dim, out_features, bias=False)
        att_width = 3 * out_features
        self.att = nn.Parameter(torch.empty(1, att_width))
        nn.init.xavier_uniform_(self.att)

    @staticmethod
    def _require_finite(name: str, tensor: Tensor) -> None:
        if not torch.isfinite(tensor).all():
            raise ValueError(f"HyperbolicAttentionConv recibió {name} no finito")

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        k: Tensor,
        *,
        edge_attr: Tensor | None = None,
        edge_index_has_self_loops: bool = False,
    ) -> Tensor:
        self._require_finite("input", x)
        N = x.size(0)
        if edge_attr is None:
            raise ValueError(
                "HyperbolicAttentionConv requiere edge_attr según el contrato "
                "oficial del benchmark"
            )
        expected_shape = (edge_index.shape[1], self.edge_attr_dim)
        if tuple(edge_attr.shape) != expected_shape:
            raise ValueError(
                "edge_attr debe coincidir con edge_index y edge_attr_dim, "
                f"esperado {expected_shape}, recibido {tuple(edge_attr.shape)}"
            )
        edge_attr = edge_attr.to(dtype=x.dtype)
        self._require_finite("edge_attr", edge_attr)

        if not edge_index_has_self_loops:
            edge_index, edge_attr = add_remaining_self_loops(
                edge_index,
                edge_attr=edge_attr,
                fill_value=0.0,
                num_nodes=N,
            )
        src, dst = edge_index[0], edge_index[1]

        h = self.linear(x, k)
        self._require_finite("projected manifold features", h)

        h_spatial = h[..., 1:]
        attention_inputs = [h_spatial[src], h_spatial[dst]]
        projected_edge_attr = self.edge_proj(edge_attr)
        self._require_finite("projected edge_attr", projected_edge_attr)
        attention_inputs.append(projected_edge_attr)
        alpha = (self.att * torch.cat(attention_inputs, dim=-1)).sum(dim=-1)
        alpha = F.leaky_relu(alpha, negative_slope=self.negative_slope)

        alpha = softmax(alpha, dst, num_nodes=N)
        alpha = F.dropout(alpha, p=self.attention_dropout, training=self.training)
        self._require_finite("attention weights", alpha)

        h_tangent = self.manifold.logmap0(h, k)
        msg = alpha.unsqueeze(-1) * h_tangent[src]
        agg = scatter(msg, dst, dim=0, dim_size=N, reduce='sum')
        out_tangent = agg + h_tangent
        out = self.manifold.expmap0(out_tangent, k)

        out = self.manifold.projx(out, k)
        self._require_finite("output", out)
        return out
