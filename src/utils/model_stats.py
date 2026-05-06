"""Helpers para auditoría de capacidad de los modelos."""

from __future__ import annotations

import torch.nn as nn

__all__ = [
    "count_trainable_parameters",
    "count_official_resmlp_trainable_parameters",
    "build_capacity_audit",
]


def count_trainable_parameters(model: nn.Module) -> int:
    """Número de parámetros entrenables del modelo."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def count_official_resmlp_trainable_parameters(
    input_dim: int,
    output_dim: int,
) -> int:
    """Presupuesto de parámetros entrenables del ResMLP oficial de referencia."""
    if input_dim <= 0:
        raise ValueError(f"input_dim debe ser > 0, recibido {input_dim}")
    if output_dim <= 0:
        raise ValueError(f"output_dim debe ser > 0, recibido {output_dim}")

    from src.config import TABULAR_MODEL_DEFAULTS
    from src.models.mlp import MLP

    reference_model = MLP(
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=int(TABULAR_MODEL_DEFAULTS["hidden_dim"]),
        num_blocks=int(TABULAR_MODEL_DEFAULTS["num_blocks"]),
        dropout=float(TABULAR_MODEL_DEFAULTS["dropout"]),
    )
    return count_trainable_parameters(reference_model)


def build_capacity_audit(
    model: nn.Module,
    *,
    official_resmlp_trainable_parameters: int,
) -> dict[str, float | int]:
    """Auditoría serializable comparando el modelo con el ResMLP oficial."""
    if official_resmlp_trainable_parameters <= 0:
        raise ValueError(
            "official_resmlp_trainable_parameters debe ser > 0, "
            f"recibido {official_resmlp_trainable_parameters}"
        )

    trainable_parameters = count_trainable_parameters(model)
    return {
        "trainable_parameters": trainable_parameters,
        "official_resmlp_trainable_parameters": int(
            official_resmlp_trainable_parameters
        ),
        "trainable_parameter_ratio_vs_official_resmlp": (
            trainable_parameters / float(official_resmlp_trainable_parameters)
        ),
    }
