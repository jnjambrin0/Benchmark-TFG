"""ResMLP tabular oficial del benchmark."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

__all__ = ["MLP"]


class _ResidualBlock(nn.Module):
    """Bloque feed-forward residual con anchura oculta fija."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.linear(x)
        x = self.norm(x)
        x = self.activation(x)
        x = self.dropout(x)
        return residual + x


class MLP(nn.Module):
    """ResMLP ligero para clasificación tabular multiclase.

    Estructura: stem (Linear → LayerNorm → GELU), N bloques residuales de
    anchura fija ``hidden_dim`` y cabeza ``Linear(hidden_dim → output_dim)``.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        if input_dim <= 0:
            raise ValueError(f"input_dim debe ser > 0, recibido {input_dim}")
        if output_dim <= 0:
            raise ValueError(f"output_dim debe ser > 0, recibido {output_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim debe ser > 0, recibido {hidden_dim}")
        if num_blocks <= 0:
            raise ValueError(f"num_blocks debe ser > 0, recibido {num_blocks}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout debe estar en [0.0, 1.0), recibido {dropout}")

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout_prob = dropout

        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [_ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, output_dim)

        logger.info(
            "ResMLP creado: input=%d hidden=%d blocks=%d output=%d dropout=%.2f",
            input_dim,
            hidden_dim,
            num_blocks,
            output_dim,
            dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError(f"x debe ser 2D [batch, features], recibido {tuple(x.shape)}")
        if x.shape[1] != self.input_dim:
            raise ValueError(
                f"x debe tener {self.input_dim} características, recibido {x.shape[1]}"
            )

        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)
