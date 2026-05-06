"""Utilidades numéricas para operaciones en geometría hiperbólica."""

import torch
from torch import Tensor

__all__ = ["safe_acosh", "safe_arctanh", "clamp_norm", "init_near_origin"]


def safe_acosh(x: Tensor, eps: float = 1e-6) -> Tensor:
    """acosh estable: clampa la entrada a [1+eps, ∞) para evitar gradientes infinitos en x=1."""
    clamped = torch.clamp(x, min=1.0 + eps)
    return torch.acosh(clamped)


def safe_arctanh(x: Tensor, eps: float = 1e-6) -> Tensor:
    """arctanh estable: clampa la entrada a (-1+eps, 1-eps) para evitar la divergencia en ±1."""
    clamped = torch.clamp(x, min=-1.0 + eps, max=1.0 - eps)
    return torch.atanh(clamped)


def clamp_norm(x: Tensor, max_norm: float, eps: float = 1e-5) -> Tensor:
    """Limita la norma L2 por vector (última dimensión) a como mucho ``max_norm``."""
    if max_norm <= 0:
        raise ValueError(f"max_norm debe ser positivo, recibido {max_norm}")
    norms = torch.norm(x, p=2, dim=-1, keepdim=True)
    scale = torch.clamp(norms, max=max_norm) / (norms + eps)
    return x * scale


def init_near_origin(shape: tuple, scale: float = 0.001) -> Tensor:
    """Genera puntos cerca del origen del hiperboloide de Lorentz (componente temporal en 0, k=1)."""
    if shape[-1] < 2:
        raise ValueError(
            f"La última dimensión debe ser >= 2 (tiempo + ≥1 espacial), recibido {shape}"
        )
    d = shape[-1]
    spatial = torch.randn(*shape[:-1], d - 1) * scale
    spatial_norm_sq = (spatial * spatial).sum(dim=-1, keepdim=True)
    t = torch.sqrt(1.0 + spatial_norm_sq)
    return torch.cat([t, spatial], dim=-1).float()
