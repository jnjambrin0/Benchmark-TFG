"""Conteos y pesos de clase compartidos."""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["compute_class_counts", "compute_class_weights"]


def compute_class_counts(
    labels: torch.Tensor,
    num_classes: int,
    flow_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cuenta ocurrencias por clase, deduplicando por ``flow_id`` si se pasa."""
    if num_classes < 1:
        raise ValueError(f"num_classes debe ser >= 1, recibido {num_classes}")

    labels_cpu = torch.as_tensor(labels, dtype=torch.long).detach().cpu()
    if labels_cpu.ndim != 1:
        raise ValueError(f"labels debe ser 1D, recibido shape {tuple(labels_cpu.shape)}")
    if labels_cpu.numel() == 0:
        return torch.zeros(num_classes, dtype=torch.float32)
    if ((labels_cpu < 0) | (labels_cpu >= num_classes)).any():
        bad_labels = labels_cpu[(labels_cpu < 0) | (labels_cpu >= num_classes)].unique().tolist()
        raise ValueError(
            f"labels deben estar en [0, {num_classes}), recibido {bad_labels}"
        )

    labels_np = labels_cpu.numpy()
    if flow_ids is not None:
        flow_ids_cpu = torch.as_tensor(flow_ids, dtype=torch.long).detach().cpu()
        if flow_ids_cpu.ndim != 1:
            raise ValueError(
                f"flow_ids debe ser 1D, recibido shape {tuple(flow_ids_cpu.shape)}"
            )
        if flow_ids_cpu.numel() != labels_cpu.numel():
            raise ValueError(
                "flow_ids debe tener la misma longitud que labels: "
                f"{flow_ids_cpu.numel()} vs {labels_cpu.numel()}"
            )
        if (flow_ids_cpu < 0).any():
            raise ValueError("flow_ids debe ser no negativo cuando se proporciona")

        flow_ids_np = flow_ids_cpu.numpy()
        sort_order = np.argsort(flow_ids_np, kind="mergesort")
        sorted_flow_ids = flow_ids_np[sort_order]
        unique_mask = np.ones(sorted_flow_ids.shape[0], dtype=bool)
        unique_mask[1:] = sorted_flow_ids[1:] != sorted_flow_ids[:-1]
        unique_indices = sort_order[unique_mask]
        labels_np = labels_np[unique_indices]

    counts = np.bincount(labels_np, minlength=num_classes).astype(np.float32, copy=False)
    return torch.from_numpy(counts)


def compute_class_weights(
    labels: torch.Tensor,
    num_classes: int,
    flow_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pesos por clase como inverso de la raíz de la frecuencia, normalizados."""
    counts = compute_class_counts(labels, num_classes, flow_ids=flow_ids)
    class_weights = 1.0 / torch.sqrt(counts.clamp(min=1.0))
    class_weights /= class_weights.sum()
    return class_weights.to(torch.float32)
