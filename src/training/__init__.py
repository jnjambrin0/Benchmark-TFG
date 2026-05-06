"""Training: métricas, losses y trainers del benchmark."""

from src.training.class_weights import compute_class_counts, compute_class_weights
from src.training.graph_trainer import GraphTrainer
from src.training.losses import WeightedCrossEntropy
from src.training.metrics import MetricsCalculator
from src.training.trainer import NonFiniteTrainingError, Trainer
from src.utils.split_contract import (
    compute_macro_f1_present_from_confusion_matrix,
    resolve_validation_monitor_metric,
    summarize_confusion_matrix_support,
    summarize_label_support,
    summarize_split_support,
)

__all__ = [
    "compute_class_counts",
    "compute_class_weights",
    "compute_macro_f1_present_from_confusion_matrix",
    "MetricsCalculator",
    "WeightedCrossEntropy",
    "NonFiniteTrainingError",
    "resolve_validation_monitor_metric",
    "Trainer",
    "GraphTrainer",
    "summarize_confusion_matrix_support",
    "summarize_label_support",
    "summarize_split_support",
]
