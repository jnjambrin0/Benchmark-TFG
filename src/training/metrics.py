"""Métricas oficiales del benchmark para evaluación multiclase."""

from typing import Union

import numpy as np
import torch

from src.utils.split_contract import summarize_confusion_matrix_support

__all__ = ["MetricsCalculator"]


def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    raise TypeError(f"Se esperaba torch.Tensor o np.ndarray, recibido {type(x)}")


def _validate_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> None:
    if len(y_true) == 0:
        raise ValueError("y_true está vacío")
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Longitudes distintas: y_true={len(y_true)}, y_pred={len(y_pred)}"
        )
    if num_classes < 1:
        raise ValueError(f"num_classes debe ser >= 1, recibido {num_classes}")
    if (y_true < 0).any() or (y_pred < 0).any():
        raise ValueError("Las etiquetas deben ser no negativas")
    if len(y_true) > 0 and int(max(y_true.max(), y_pred.max())) >= num_classes:
        raise ValueError(
            f"Etiqueta fuera del rango configurado [0, {num_classes - 1}]"
        )


def _resolve_num_classes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    configured_num_classes: int | None,
) -> int:
    if configured_num_classes is not None:
        return int(configured_num_classes)
    return int(max(y_true.max(), y_pred.max())) + 1


def _accumulate_confusion_matrix(
    cm: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Acumula un batch en una matriz de confusión existente."""
    _validate_labels(y_true, y_pred, num_classes)
    flat_indices = y_true * num_classes + y_pred
    counts = np.bincount(
        flat_indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)
    cm += counts.astype(cm.dtype, copy=False)
    return cm


def _compute_classification_metrics_from_cm(cm: np.ndarray) -> dict:
    """Métricas deterministas a partir de la matriz de confusión."""
    total = int(cm.sum())
    if total == 0:
        raise ValueError("No hay muestras para calcular métricas")

    tp = np.diag(cm).astype(np.float64)
    row_sum = cm.sum(axis=1).astype(np.float64)
    col_sum = cm.sum(axis=0).astype(np.float64)
    fp = col_sum - tp
    fn = row_sum - tp

    with np.errstate(divide="ignore", invalid="ignore"):
        recall_pc = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1_pc = np.where(
            2 * tp + fp + fn > 0,
            2 * tp / (2 * tp + fp + fn),
            0.0,
        )

    true_present_mask = row_sum > 0
    balanced_accuracy = (
        float(np.mean(recall_pc[true_present_mask])) if true_present_mask.any() else 0.0
    )
    weighted_f1 = float(np.average(f1_pc, weights=row_sum)) if row_sum.sum() > 0 else 0.0

    metrics = {
        "accuracy": float(np.trace(cm)) / float(total),
        "macro_f1": float(np.mean(f1_pc)),
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy,
        "f1_per_class": {
            int(class_id): float(f1_pc[class_id]) for class_id in range(len(f1_pc))
        },
    }
    metrics.update(summarize_confusion_matrix_support(cm))
    return metrics


class MetricsCalculator:
    """Calcula las métricas oficiales del benchmark multiclase."""

    def __init__(self, num_classes: int | None = None) -> None:
        # ``num_classes`` opcional: si se omite, se infiere por max(y) + 1.
        self.num_classes = num_classes

    def compute(
        self,
        y_true: Union[torch.Tensor, np.ndarray],
        y_pred: Union[torch.Tensor, np.ndarray],
        y_prob: Union[torch.Tensor, np.ndarray, None] = None,
    ) -> dict:
        """Calcula métricas (``y_prob`` se ignora; presente por compatibilidad)."""
        y_true = _to_numpy(y_true).astype(np.intp)
        y_pred = _to_numpy(y_pred).astype(np.intp)
        if len(y_true) == 0:
            raise ValueError("y_true está vacío")

        num_classes = _resolve_num_classes(
            y_true, y_pred, self.num_classes,
        )
        _validate_labels(y_true, y_pred, num_classes)

        cm = self.compute_confusion_matrix(y_true, y_pred)
        if cm.shape[0] != num_classes:
            raise ValueError(
                f"Forma de matriz de confusión incoherente: {cm.shape} vs num_classes={num_classes}"
            )
        return self.compute_from_confusion_matrix(cm)

    def compute_from_confusion_matrix(self, cm: np.ndarray) -> dict:
        """Métricas oficiales desde una matriz de confusión preagregada."""
        if not isinstance(cm, np.ndarray):
            raise TypeError(f"Se esperaba np.ndarray, recibido {type(cm)}")
        if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
            raise ValueError(f"La matriz de confusión debe ser cuadrada, recibido shape {cm.shape}")
        if cm.shape[0] < 1:
            raise ValueError("La matriz de confusión no puede estar vacía")
        if (cm < 0).any():
            raise ValueError("La matriz de confusión debe ser no negativa")
        if self.num_classes is not None and cm.shape[0] != int(self.num_classes):
            raise ValueError(
                "La forma de la matriz de confusión no coincide con el espacio configurado: "
                f"{cm.shape[0]} != {self.num_classes}"
            )
        return _compute_classification_metrics_from_cm(cm)

    def compute_confusion_matrix(
        self,
        y_true: Union[torch.Tensor, np.ndarray],
        y_pred: Union[torch.Tensor, np.ndarray],
    ) -> np.ndarray:
        """Construye la matriz de confusión desde etiquetas y predicciones."""
        y_true = _to_numpy(y_true).astype(np.intp)
        y_pred = _to_numpy(y_pred).astype(np.intp)
        if len(y_true) == 0:
            raise ValueError("y_true está vacío")
        num_classes = _resolve_num_classes(y_true, y_pred, self.num_classes)
        cm = np.zeros((num_classes, num_classes), dtype=np.int64)
        return _accumulate_confusion_matrix(cm, y_true, y_pred, num_classes)
