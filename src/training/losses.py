"""Funciones de pérdida del benchmark oficial."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["WeightedCrossEntropy"]


class WeightedCrossEntropy(nn.Module):
    """Cross-Entropy con pesos por clase opcionales.

    Wrapper sobre ``F.cross_entropy`` que registra los pesos como buffer para
    que se desplacen automáticamente con ``.to(device)``.
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.reduction = reduction

        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.register_buffer("weight", None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits, targets, weight=self.weight, reduction=self.reduction
        )
