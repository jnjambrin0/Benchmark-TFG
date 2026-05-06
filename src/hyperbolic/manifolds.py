"""Manifold de Lorentz con curvatura aprendible.

Encapsula la geometría del hiperboloide de Lorentz en una clase sin estado que recibe
``k`` como tensor diferenciable, permitiendo curvatura aprendible por capa sin romper el
grafo de cómputo (como sí ocurriría con ``geoopt.Lorentz``). Las operaciones
trascendentales se ejecutan en CPU para estabilidad en MPS.
"""

import torch
from torch import Tensor

from src.hyperbolic.utils import safe_acosh
from src.utils.device import cpu_operation

__all__ = ["LorentzManifold"]


def _minkowski_inner(u: Tensor, v: Tensor) -> Tensor:
    # <u,v>_L = -u_0 v_0 + sum(u_i v_i)
    time = -u[..., 0:1] * v[..., 0:1]
    space = (u[..., 1:] * v[..., 1:]).sum(dim=-1, keepdim=True)
    return (time + space).squeeze(-1)


def _projx(x: Tensor, k: Tensor) -> Tensor:
    # Proyecta el punto al hiperboloide -t^2 + ||s||^2 = -k
    spatial = x[..., 1:]
    spatial_norm_sq = (spatial * spatial).sum(dim=-1, keepdim=True)
    t = torch.sqrt(k + spatial_norm_sq)
    return torch.cat([t, spatial], dim=-1)


def _expmap0(v: Tensor, k: Tensor, max_theta: float = 38.0) -> Tensor:
    # Limita theta para evitar overflow de sinh/cosh en float32.
    sqrt_k = torch.sqrt(k)
    spatial = v[..., 1:]
    v_norm = torch.norm(spatial, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    theta = (v_norm / sqrt_k).clamp(max=max_theta)
    t = sqrt_k * torch.cosh(theta)
    s = sqrt_k * torch.sinh(theta) * spatial / v_norm
    return _projx(torch.cat([t, s], dim=-1), k)


def _logmap0(y: Tensor, k: Tensor) -> Tensor:
    # Denominador con norma espacial para evitar cancelación catastrófica cerca del origen.
    sqrt_k = torch.sqrt(k)
    spatial = y[..., 1:]
    s_norm = torch.norm(spatial, p=2, dim=-1, keepdim=True).clamp_min(1e-6)
    alpha = y[..., 0:1] / sqrt_k
    theta = safe_acosh(alpha)
    v_spatial = sqrt_k * theta * spatial / s_norm
    v_time = torch.zeros_like(y[..., 0:1])
    return torch.cat([v_time, v_spatial], dim=-1)


def _distance(x: Tensor, y: Tensor, k: Tensor) -> Tensor:
    inner = _minkowski_inner(x, y)
    return torch.sqrt(k) * safe_acosh(-inner / k)


class LorentzManifold:
    """Operaciones en el manifold de Lorentz con curvatura diferenciable."""

    def minkowski_inner(self, u: Tensor, v: Tensor) -> Tensor:
        """Producto interno de Lorentz: <u,v>_L = -u_0 v_0 + sum(u_i v_i)."""
        return _minkowski_inner(u, v)

    def projx(self, x: Tensor, k: Tensor) -> Tensor:
        """Proyecta el punto al hiperboloide -t^2 + ||s||^2 = -k."""
        return _projx(x, k)

    def expmap0(self, v: Tensor, k: Tensor) -> Tensor:
        """Mapa exponencial desde el espacio tangente en el origen al manifold."""
        return cpu_operation(_expmap0, v, k)

    def logmap0(self, y: Tensor, k: Tensor) -> Tensor:
        """Mapa logarítmico desde el manifold al espacio tangente en el origen."""
        return cpu_operation(_logmap0, y, k)

    def distance(self, x: Tensor, y: Tensor, k: Tensor) -> Tensor:
        """Distancia geodésica entre dos puntos del manifold."""
        return cpu_operation(_distance, x, y, k)

    def proju(self, x: Tensor, v: Tensor, k: Tensor) -> Tensor:
        """Proyecta el vector v al espacio tangente en x."""
        inner = _minkowski_inner(x, v)
        return v + inner.unsqueeze(-1) * x / k

    def origin(self, d: int, k: Tensor) -> Tensor:
        """Punto origen [sqrt(k), 0, ..., 0] de dimensión d."""
        sqrt_k = torch.sqrt(k).reshape(1)
        spatial = torch.zeros(d - 1, dtype=k.dtype, device=k.device)
        return torch.cat([sqrt_k, spatial], dim=0)

    def to_poincare(self, x: Tensor, k: Tensor) -> Tensor:
        """Proyección estereográfica de Lorentz a la bola de Poincaré."""
        return x[..., 1:] / (x[..., 0:1] + torch.sqrt(k))

    def check_point_on_manifold(
        self, x: Tensor, k: Tensor, atol: float = 1e-4
    ) -> bool:
        """Comprueba si x cumple -t^2 + ||s||^2 = -k."""
        t = x[..., 0]
        spatial = x[..., 1:]
        constraint = -t ** 2 + (spatial ** 2).sum(dim=-1)
        target = -k * torch.ones_like(constraint)
        return torch.allclose(constraint, target, atol=atol)
