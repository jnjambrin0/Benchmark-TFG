"""Diagnóstico del soporte por clase y selección de la métrica de monitor."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.config import NUM_CLASSES

__all__ = [
    "compute_macro_f1_present_from_confusion_matrix",
    "resolve_validation_monitor_metric",
    "summarize_confusion_matrix_support",
    "summarize_label_support",
    "summarize_split_support",
]


def _normalize_label_counts(
    label_counts: Sequence[int] | np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
) -> list[int]:
    """Valida y normaliza un vector de conteos de longitud fija."""
    counts = np.asarray(label_counts, dtype=np.int64)
    if counts.ndim != 1:
        raise ValueError(f"label_counts debe ser 1D, recibido shape {counts.shape}")
    if counts.shape[0] != num_classes:
        raise ValueError(
            f"label_counts debe tener {num_classes} entradas, recibido {counts.shape[0]}"
        )
    if (counts < 0).any():
        raise ValueError("label_counts debe ser no negativo")
    return [int(value) for value in counts.tolist()]


def summarize_label_support(
    label_counts: Sequence[int] | np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Resume el soporte de clases en un split evaluado."""
    normalized_counts = _normalize_label_counts(label_counts, num_classes=num_classes)
    present_classes = [
        class_id for class_id, count in enumerate(normalized_counts) if count > 0
    ]
    missing_classes = [
        class_id for class_id in range(num_classes) if class_id not in present_classes
    ]
    support_by_class = {
        str(class_id): int(normalized_counts[class_id]) for class_id in range(num_classes)
    }
    ceiling_fixed7 = (
        float(len(present_classes) / num_classes) if sum(normalized_counts) > 0 else 0.0
    )
    return {
        "present_classes": present_classes,
        "missing_classes": missing_classes,
        "support_by_class": support_by_class,
        "ceiling_fixed7": ceiling_fixed7,
    }


def summarize_split_support(
    label_counts: Sequence[int] | np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    num_rows: int | None = None,
    days: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Soporte del split más contexto de ejecución (filas y días)."""
    summary = summarize_label_support(label_counts, num_classes=num_classes)
    summary["coverage_complete"] = not bool(summary["missing_classes"])
    if num_rows is not None:
        summary["num_rows"] = int(num_rows)
    if days is not None:
        summary["days"] = sorted({str(day) for day in days})
    return summary


def compute_macro_f1_present_from_confusion_matrix(cm: np.ndarray) -> float:
    """Macro-F1 calculada solo sobre las clases con soporte en y_true."""
    if not isinstance(cm, np.ndarray):
        raise TypeError(f"Se esperaba np.ndarray, recibido {type(cm)}")
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(f"La matriz de confusión debe ser cuadrada, recibido shape {cm.shape}")
    if cm.shape[0] < 1:
        raise ValueError("La matriz de confusión no puede estar vacía")
    if (cm < 0).any():
        raise ValueError("La matriz de confusión debe ser no negativa")

    tp = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    fp = col_sum - tp
    fn = row_sum - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_pc = np.where(
            2 * tp + fp + fn > 0,
            2 * tp / (2 * tp + fp + fn),
            0.0,
        )
    present_mask = row_sum > 0
    if not present_mask.any():
        return 0.0
    return float(np.mean(f1_pc[present_mask]))


def summarize_confusion_matrix_support(cm: np.ndarray) -> dict[str, Any]:
    """Soporte derivado de una matriz de confusión."""
    label_counts = cm.sum(axis=1).astype(np.int64)
    diagnostics = summarize_label_support(label_counts)
    diagnostics["macro_f1_present"] = compute_macro_f1_present_from_confusion_matrix(cm)
    return diagnostics


def resolve_validation_monitor_metric(
    label_counts: Sequence[int] | np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
) -> str:
    """Métrica oficial de monitorización en validación."""
    _normalize_label_counts(label_counts, num_classes=num_classes)
    return "val_macro_f1"
