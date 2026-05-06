"""Entrena los modelos de grafo oficiales sobre el layout de grafos plano."""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BENCHMARK_ID,
    BENCHMARK_SPLIT,
    BENCHMARK_SEEDS,
    DEVICE_POLICY_CHOICES,
    GATV2_MODEL_DEFAULTS,
    GATV2_TRAINING_DEFAULTS,
    GRAPH_EDGE_SEMANTICS,
    GRAPH_EDGE_ATTR_NAMES,
    GRAPH_RUNTIME_DEFAULTS,
    HAGNN_MODEL_DEFAULTS,
    NUM_CLASSES,
    PATHS,
    SEED,
)
from src.data import (
    GraphDataset,
    create_graph_dataloaders,
    move_graph_batch_to_device,
    resolve_graph_batch_budget_metric,
    resolve_graph_feature_dims,
)
from src.models import GATv2FlowClassifier, HAGNN
from src.training import (
    GraphTrainer,
    MetricsCalculator,
    NonFiniteTrainingError,
    WeightedCrossEntropy,
    compute_class_weights,
    resolve_validation_monitor_metric,
    summarize_split_support,
)
from src.utils.device import DeviceResolution, resolve_model_device
from src.utils.mps import apply_mps_memory_guardrail, validate_mps_memory_fraction
from src.utils.model_stats import (
    build_capacity_audit,
    count_official_resmlp_trainable_parameters,
)
from src.utils.reproducibility import get_git_commit_hash, set_seed
from src.utils.run_artifacts import (
    OFFICIAL_SUCCESS_ARTIFACTS,
    cleanup_run_artifacts,
    load_json_file,
    write_split_evaluation_artifacts,
    write_json,
)

logger = logging.getLogger(__name__)

__all__ = ["train_graph", "main"]


def _compute_confusion_matrix(
    model: torch.nn.Module,
    loader: object,
    device: torch.device,
) -> np.ndarray:
    """Recoge predicciones sobre batches de grafos y devuelve la matriz de confusión."""
    model.eval()
    metrics = MetricsCalculator(num_classes=NUM_CLASSES)
    confusion_matrix_accum: np.ndarray | None = None
    batch_spec = getattr(loader.dataset, "batch_spec", None)
    runtime_metadata = getattr(loader.dataset, "runtime_metadata", None)
    with torch.inference_mode():
        for batch in loader:
            batch = move_graph_batch_to_device(
                batch,
                device,
                batch_spec,
                runtime_metadata=runtime_metadata,
            )
            logits = model(batch)
            flow_labels = batch.y[batch.flow_mask].detach().cpu()
            preds = logits.argmax(dim=1).detach().cpu()
            batch_cm = metrics.compute_confusion_matrix(flow_labels, preds)
            if confusion_matrix_accum is None:
                confusion_matrix_accum = batch_cm
            else:
                confusion_matrix_accum += batch_cm
            del batch, logits, flow_labels, preds, batch_cm
            if device.type == "mps" and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
            elif device.type == "cuda":
                torch.cuda.empty_cache()

    if confusion_matrix_accum is None:
        raise RuntimeError("No hay batches finitos disponibles para construir la matriz de confusión")
    return confusion_matrix_accum


def _evaluate_split(
    model: torch.nn.Module,
    loader: object,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evalúa un split de grafos a partir de su matriz de confusión."""
    confusion_matrix = _compute_confusion_matrix(model, loader, device)
    metrics = MetricsCalculator(num_classes=NUM_CLASSES).compute_from_confusion_matrix(
        confusion_matrix
    )
    return metrics, confusion_matrix


def _resolve_monitor_metric(val_label_counts: list[int]) -> str:
    """Métrica efectiva de validación para los baselines de grafo oficiales."""
    return resolve_validation_monitor_metric(val_label_counts, num_classes=NUM_CLASSES)


def _resolve_split_label_counts(
    split_name: str,
    dataset: GraphDataset,
    loader: object,
) -> list[int]:
    """Conteos por clase desde el metadata o iterando el loader."""
    if dataset.metadata is not None and "label_counts" in dataset.metadata:
        counts = torch.tensor(dataset.metadata["label_counts"], dtype=torch.long)
        return counts.tolist()

    logger.warning(
        "Metadata del split=%s sin label_counts; se itera el loader",
        split_name,
    )
    all_labels = []
    for batch in loader:
        all_labels.append(batch.y[batch.flow_mask].detach().cpu())
    if not all_labels:
        return [0] * NUM_CLASSES
    return torch.bincount(torch.cat(all_labels), minlength=NUM_CLASSES).tolist()


def _load_graph_split_metadata(graphs_dir: Path) -> dict[str, dict[str, Any]]:
    """Carga el metadata de los splits canónicos train/val/test."""
    return {
        split_name: load_json_file(graphs_dir / split_name / "metadata.json")
        for split_name in ("train", "val", "test")
    }


def _resolve_graph_split_support(
    split_name: str,
    split_metadata: dict[str, Any] | None,
    dataset: GraphDataset,
    loader: object,
) -> dict[str, Any]:
    """Soporte del split desde el metadata o, si falta, desde el loader."""
    if isinstance(split_metadata, dict) and "label_counts" in split_metadata:
        return summarize_split_support(
            split_metadata["label_counts"],
            num_rows=split_metadata.get(
                "serialized_flow_nodes",
                split_metadata.get("retained_flow_ids"),
            ),
            days=split_metadata.get("days"),
        )

    label_counts = _resolve_split_label_counts(split_name, dataset, loader)
    return summarize_split_support(label_counts)


def _log_split_support(split_name: str, split_support: dict[str, Any]) -> None:
    """Resumen compacto del soporte del split."""
    logger.info(
        "Soporte split %s: filas=%d days=%s presentes=%s ausentes=%s "
        "coverage_complete=%s ceiling_fixed7=%.4f support=%s",
        split_name,
        int(split_support.get("num_rows", 0)),
        split_support.get("days", []),
        split_support["present_classes"],
        split_support["missing_classes"],
        split_support["coverage_complete"],
        split_support["ceiling_fixed7"],
        split_support["support_by_class"],
    )


def _resolve_output_dir(
    model_name: str,
    output_dir: Path | None,
    seed: int,
) -> Path:
    """Directorio de salida del run de grafos."""
    if output_dir is not None:
        return Path(output_dir)
    return PATHS["RESULTS"] / model_name / f"seed_{seed}"


def _labels_from_counts(counts: list[int]) -> torch.Tensor:
    """Expande conteos de clase a un tensor de labels para el cálculo compartido de pesos."""
    count_tensor = torch.tensor(counts, dtype=torch.long)
    class_ids = torch.arange(len(counts), dtype=torch.long)
    return torch.repeat_interleave(class_ids, count_tensor)


def _resolve_device(
    model_name: str,
    device_policy: str | None = None,
) -> DeviceResolution:
    """Resuelve el device oficial para un modelo de grafo."""
    if model_name not in {"gatv2", "hagnn"}:
        raise ValueError(f"Modelo de grafo no soportado: {model_name}")
    return resolve_model_device(model_name, device_policy)


def _log_device_policy(
    model_name: str,
    device_resolution: DeviceResolution,
    runtime_policy: dict[str, Any],
) -> None:
    """Resumen explícito de la política de device para entrenamiento de grafos."""
    logger.info(
        "Política device: model=%s request=%s resolved=%s reason=%s "
        "mps_available=%s pytorch_enable_mps_fallback=%s",
        model_name,
        device_resolution.requested_policy,
        device_resolution.device,
        device_resolution.reason,
        device_resolution.mps_available,
        device_resolution.pytorch_enable_mps_fallback,
    )
    logger.info(
        "Política memoria: mps_fraction=%.2f telemetry=%s telemetry_interval=%d",
        float(runtime_policy["mps_per_process_memory_fraction"]),
        bool(runtime_policy["mps_memory_telemetry_enabled"]),
        int(runtime_policy["mps_memory_telemetry_interval"]),
    )
    if (
        model_name == "hagnn"
        and device_resolution.requested_policy == "auto"
        and device_resolution.mps_available
        and device_resolution.device.type == "cpu"
    ):
        logger.info(
            "HAGNN auto: se selecciona CPU como ruta segura oficial en un host con MPS."
        )
    if (
        model_name == "gatv2"
        and device_resolution.requested_policy == "auto"
        and device_resolution.mps_available
        and device_resolution.device.type == "cpu"
    ):
        logger.info(
            "GATv2 auto: se selecciona CPU como ruta segura oficial en un host con MPS "
            "porque el forward puede crecer phys_footprint en Apple Silicon."
        )
    if (
        model_name in {"gatv2", "hagnn"}
        and device_resolution.requested_policy == "mps"
        and device_resolution.device.type == "mps"
    ):
        logger.warning(
            "%s corriendo en MPS por override explícito. Ruta experimental con "
            "comportamiento de memoria potencialmente inseguro en Apple Silicon.",
            model_name.upper(),
        )


def _build_model(
    model_name: str,
    input_dim: int,
    host_feat_dim: int,
) -> torch.nn.Module:
    """Instancia el modelo de grafo solicitado."""
    if model_name == "gatv2":
        return GATv2FlowClassifier(
            flow_feat_dim=input_dim,
            hidden_dim=int(GATV2_MODEL_DEFAULTS["hidden_dim"]),
            heads=int(GATV2_MODEL_DEFAULTS["heads"]),
            num_layers=int(GATV2_MODEL_DEFAULTS["num_layers"]),
            out_dim=NUM_CLASSES,
            host_feat_dim=host_feat_dim,
            dropout=float(GATV2_MODEL_DEFAULTS["dropout"]),
            concat=bool(GATV2_MODEL_DEFAULTS["concat"]),
            classifier_hidden_dim=int(GATV2_MODEL_DEFAULTS["classifier_hidden_dim"]),
            attention_dropout=float(GATV2_MODEL_DEFAULTS["attention_dropout"]),
            edge_attr_dim=int(GATV2_MODEL_DEFAULTS["edge_attr_dim"]),
            activation_checkpointing=True,
        )
    if model_name == "hagnn":
        return HAGNN(
            flow_feat_dim=input_dim,
            hidden_dim=int(HAGNN_MODEL_DEFAULTS["hidden_dim"]),
            num_layers=int(HAGNN_MODEL_DEFAULTS["num_layers"]),
            out_dim=NUM_CLASSES,
            host_feat_dim=host_feat_dim,
            classifier_hidden_dim=int(HAGNN_MODEL_DEFAULTS["classifier_hidden_dim"]),
            dropout=float(HAGNN_MODEL_DEFAULTS["dropout"]),
            attention_dropout=float(HAGNN_MODEL_DEFAULTS["attention_dropout"]),
            edge_attr_dim=int(HAGNN_MODEL_DEFAULTS["edge_attr_dim"]),
            tangent_norm=str(HAGNN_MODEL_DEFAULTS["tangent_norm"]),
            tangent_norm_eps=float(HAGNN_MODEL_DEFAULTS["tangent_norm_eps"]),
            tangent_max_norm=float(HAGNN_MODEL_DEFAULTS["tangent_max_norm"]),
            activation_checkpointing=True,
        )
    raise ValueError(f"Unsupported graph model: {model_name}")


def _build_optimizer(
    model_name: str,
    model: torch.nn.Module,
) -> tuple[torch.optim.Optimizer, dict[str, float | str]]:
    """Optimizador oficial del baseline de grafo."""
    if model_name == "gatv2":
        optimizer_name = str(GATV2_TRAINING_DEFAULTS["optimizer"])
        if optimizer_name != "AdamW":
            raise ValueError(f"Optimizador no soportado para GATv2: {optimizer_name}")
        optimizer_config: dict[str, float | str] = {
            "name": optimizer_name,
            "lr": float(GATV2_TRAINING_DEFAULTS["lr"]),
            "weight_decay": float(GATV2_TRAINING_DEFAULTS["weight_decay"]),
        }
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(optimizer_config["lr"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
        return optimizer, optimizer_config

    optimizer_config = {"name": "Adam", "lr": 5e-4}
    optimizer = torch.optim.Adam(model.parameters(), lr=float(optimizer_config["lr"]))
    return optimizer, optimizer_config


def _compute_class_weights(
    train_dataset: object,
    train_loader: object,
) -> torch.Tensor:
    """Pesos por clase (sqrt-inv-freq) desde metadata o iterando los grafos."""
    dataset_metadata = getattr(train_dataset, "metadata", None)
    if dataset_metadata and "unique_label_counts" in dataset_metadata:
        labels = _labels_from_counts(dataset_metadata["unique_label_counts"])
        return compute_class_weights(labels, NUM_CLASSES)

    logger.warning("unique_label_counts ausente en metadata; iterando grafos de train (lento)")
    all_labels = []
    all_flow_ids = []
    base_dataset = getattr(train_dataset, "base_dataset", train_dataset)
    for graph in base_dataset:
        all_labels.append(graph.y[graph.flow_mask].cpu())
        all_flow_ids.append(graph.flow_id[graph.flow_mask].cpu())

    return compute_class_weights(
        torch.cat(all_labels),
        NUM_CLASSES,
        flow_ids=torch.cat(all_flow_ids),
    )


def _build_trainer_config(
    model_name: str,
    output_dir: Path,
    val_label_counts: list[int],
    runtime_policy: dict[str, Any],
) -> dict[str, Any]:
    """Config del GraphTrainer para el modelo seleccionado."""
    config: dict[str, Any] = {
        "patience": 10,
        "monitor_metric": _resolve_monitor_metric(val_label_counts),
        "checkpoint_dir": output_dir,
        "batch_size": int(runtime_policy["batch_size"]),
        "max_graphs_per_batch": int(runtime_policy["max_graphs_per_batch"]),
        "accumulation_steps": int(runtime_policy["accumulation_steps"]),
        "effective_batch_size": int(runtime_policy["effective_batch_size"]),
        "batch_budget_metric": str(runtime_policy["batch_budget_metric"]),
        "batch_budget_limit": int(runtime_policy["batch_budget_limit"]),
        "effective_batch_budget": int(runtime_policy["effective_batch_budget"]),
        "mps_memory_telemetry_enabled": bool(
            runtime_policy["mps_memory_telemetry_enabled"]
        ),
        "mps_memory_telemetry_interval": int(
            runtime_policy["mps_memory_telemetry_interval"]
        ),
    }
    if model_name == "hagnn":
        config["max_grad_norm"] = 5.0
        config["fail_on_nonfinite"] = True
    return config


def _coerce_positive_int(name: str, value: int | None) -> int | None:
    """Valida un override entero positivo opcional."""
    if value is None:
        return None
    resolved = int(value)
    if resolved <= 0:
        raise ValueError(f"{name} debe ser > 0, recibido {resolved}")
    return resolved


def _resolve_graph_runtime_policy(
    model_name: str,
    *,
    batch_size: int | None = None,
    batch_budget: int | None = None,
    batch_budget_metric: str | None = None,
    accumulation_steps: int | None = None,
    mps_memory_telemetry: bool | None = None,
    mps_memory_telemetry_interval: int | None = None,
    mps_memory_fraction: float | None = None,
) -> dict[str, Any]:
    """Resuelve la política runtime explícita para un modelo de grafo."""
    if model_name not in {"gatv2", "hagnn"}:
        raise ValueError(f"Modelo de grafo no soportado: {model_name}")

    default_batch_size = _coerce_positive_int(
        f"GRAPH_RUNTIME_DEFAULTS.batch_size_{model_name}",
        int(GRAPH_RUNTIME_DEFAULTS[f"batch_size_{model_name}"]),
    )
    default_batch_budget = _coerce_positive_int(
        f"GRAPH_RUNTIME_DEFAULTS.batch_budget_limit_{model_name}",
        int(GRAPH_RUNTIME_DEFAULTS[f"batch_budget_limit_{model_name}"]),
    )
    default_accumulation = _coerce_positive_int(
        f"GRAPH_RUNTIME_DEFAULTS.accumulation_steps_{model_name}",
        GRAPH_RUNTIME_DEFAULTS[f"accumulation_steps_{model_name}"]
    )
    default_telemetry_interval = _coerce_positive_int(
        "GRAPH_RUNTIME_DEFAULTS.mps_memory_telemetry_interval",
        int(GRAPH_RUNTIME_DEFAULTS["mps_memory_telemetry_interval"]),
    )
    resolved_batch_size = _coerce_positive_int("batch_size", batch_size)
    resolved_batch_budget = _coerce_positive_int("batch_budget", batch_budget)
    resolved_accumulation = _coerce_positive_int(
        "accumulation_steps",
        accumulation_steps,
    )
    resolved_budget_metric = resolve_graph_batch_budget_metric(
        GRAPH_RUNTIME_DEFAULTS[f"batch_budget_metric_{model_name}"]
        if batch_budget_metric is None
        else batch_budget_metric
    )
    telemetry_interval = _coerce_positive_int(
        "mps_memory_telemetry_interval",
        mps_memory_telemetry_interval,
    )

    resolved_fraction = validate_mps_memory_fraction(
        GRAPH_RUNTIME_DEFAULTS["mps_per_process_memory_fraction"]
        if mps_memory_fraction is None
        else mps_memory_fraction
    )

    effective_batch_size = (
        int(resolved_batch_size or default_batch_size)
        * int(resolved_accumulation or default_accumulation)
    )
    effective_batch_budget = (
        int(resolved_batch_budget or default_batch_budget)
        * int(resolved_accumulation or default_accumulation)
    )
    return {
        "batch_size": int(resolved_batch_size or default_batch_size),
        "max_graphs_per_batch": int(resolved_batch_size or default_batch_size),
        "batch_budget_metric": resolved_budget_metric,
        "batch_budget_limit": int(resolved_batch_budget or default_batch_budget),
        "accumulation_steps": int(resolved_accumulation or default_accumulation),
        "effective_batch_size": effective_batch_size,
        "effective_batch_budget": effective_batch_budget,
        "mps_memory_telemetry_enabled": (
            bool(GRAPH_RUNTIME_DEFAULTS["mps_memory_telemetry_enabled"])
            if mps_memory_telemetry is None
            else bool(mps_memory_telemetry)
        ),
        "mps_memory_telemetry_interval": int(
            telemetry_interval or default_telemetry_interval
        ),
        "mps_per_process_memory_fraction": resolved_fraction,
    }


def _build_capacity_metadata(
    model: torch.nn.Module,
    *,
    official_resmlp_trainable_parameters: int,
) -> dict[str, float | int]:
    """Metadata de parámetros entrenables para auditabilidad."""
    return build_capacity_audit(
        model,
        official_resmlp_trainable_parameters=official_resmlp_trainable_parameters,
    )


def _log_model_capacity(
    model_name: str,
    model: torch.nn.Module,
    capacity_audit: dict[str, float | int],
) -> None:
    """Resumen explícito de capacidad del baseline de grafo seleccionado."""
    trainable_parameters = int(capacity_audit["trainable_parameters"])
    official_resmlp_trainable_parameters = int(
        capacity_audit["official_resmlp_trainable_parameters"]
    )
    trainable_parameter_ratio_vs_official_resmlp = float(
        capacity_audit["trainable_parameter_ratio_vs_official_resmlp"]
    )
    if model_name == "gatv2":
        logger.info(
            "Capacidad modelo: model=%s trainable_parameters=%d hidden_dim=%d "
            "effective_hidden_dim=%d heads=%d layers=%d classifier_hidden_dim=%d "
            "dropout=%.2f attention_dropout=%.2f official_resmlp_trainable_parameters=%d "
            "ratio_vs_resmlp=%.4f",
            model_name,
            trainable_parameters,
            int(getattr(model, "hidden_dim")),
            int(getattr(model, "effective_hidden_dim")),
            int(getattr(model, "heads")),
            len(getattr(model, "convs")),
            int(getattr(model, "classifier_hidden_dim")),
            float(getattr(model.feature_dropout, "p")),
            float(getattr(model, "attention_dropout")),
            official_resmlp_trainable_parameters,
            trainable_parameter_ratio_vs_official_resmlp,
        )
        return

    logger.info(
        "Capacidad modelo: model=%s trainable_parameters=%d hidden_dim=%d "
        "layers=%d classifier_hidden_dim=%d dropout=%.2f attention_dropout=%.2f "
        "official_resmlp_trainable_parameters=%d ratio_vs_resmlp=%.4f",
        model_name,
        trainable_parameters,
        int(getattr(model, "hidden_dim")),
        len(getattr(model, "convs")),
        int(getattr(model, "classifier_hidden_dim")),
        float(getattr(model.encoder_dropout, "p")),
        float(getattr(model, "attention_dropout")),
        official_resmlp_trainable_parameters,
        trainable_parameter_ratio_vs_official_resmlp,
    )


def _build_dataset_signature(
    processed_metadata: dict[str, Any],
    graph_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Firma canónica del dataset para un run de grafos."""
    source_parquet = graph_metadata.get("source_parquet") or {}
    return {
        "dataset_id": processed_metadata.get("dataset_id"),
        "dataset_version": processed_metadata.get("dataset_version"),
        "fit_split": processed_metadata.get("fit_split"),
        "train_flow_count": processed_metadata.get("train_flow_count"),
        "train_flow_id_fingerprint": processed_metadata.get("train_flow_id_fingerprint"),
        "graph_format_version": graph_metadata.get("format_version"),
        "source_parquet_fingerprint": source_parquet.get("fingerprint"),
        "graph_flow_id_fingerprint": graph_metadata.get("flow_id_fingerprint"),
        "graph_flow_id_set_fingerprint": graph_metadata.get("flow_id_set_fingerprint"),
        "graph_retained_flow_ids": graph_metadata.get("retained_flow_ids"),
    }


def _build_run_metadata(
    model_name: str,
    model: torch.nn.Module,
    seed: int,
    graphs_dir: Path,
    processed_dir: Path,
    output_dir: Path,
    processed_metadata: dict[str, Any],
    graph_metadata: dict[str, Any],
    input_dim: int,
    host_feat_dim: int,
    trainer_config: dict[str, Any],
    optimizer_config: dict[str, float | str],
    capacity_audit: dict[str, float | int],
    max_epochs: int,
    split_support: dict[str, dict[str, Any]],
    validation_contract: dict[str, Any],
    device_resolution: DeviceResolution,
    runtime_policy: dict[str, Any],
    runtime_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Payload canónico de metadata para un experimento de grafo."""
    if model_name == "gatv2":
        model_config: dict[str, Any] = {
            "name": model_name,
            "input_dim": input_dim,
            "host_feat_dim": host_feat_dim,
            "hidden_dim": int(getattr(model, "hidden_dim")),
            "heads": int(getattr(model, "heads")),
            "num_layers": len(getattr(model, "convs")),
            "concat": bool(getattr(model, "concat")),
            "effective_hidden_dim": int(getattr(model, "effective_hidden_dim")),
            "classifier_hidden_dim": int(getattr(model, "classifier_hidden_dim")),
            "num_classes": NUM_CLASSES,
            "dropout": float(getattr(model.feature_dropout, "p")),
            "attention_dropout": float(getattr(model, "attention_dropout")),
            "activation_checkpointing": bool(getattr(model, "activation_checkpointing", False)),
            "normalization": getattr(model, "normalization"),
            "residual_mode": getattr(model, "residual_mode"),
            "edge_attr_dim": int(getattr(model, "edge_attr_dim")),
            **capacity_audit,
        }
    else:
        model_config = {
            "name": model_name,
            "input_dim": input_dim,
            "host_feat_dim": host_feat_dim,
            "hidden_dim": int(getattr(model, "hidden_dim")),
            "num_layers": len(getattr(model, "convs")),
            "num_classes": NUM_CLASSES,
            "classifier_hidden_dim": int(getattr(model, "classifier_hidden_dim")),
            "dropout": float(getattr(model.encoder_dropout, "p")),
            "attention_dropout": float(getattr(model, "attention_dropout")),
            "activation_checkpointing": bool(getattr(model, "activation_checkpointing", False)),
            "edge_attr_dim": int(getattr(model, "edge_attr_dim")),
            "tangent_norm": getattr(model, "tangent_norm"),
            "tangent_norm_eps": float(getattr(model, "tangent_norm_eps")),
            "tangent_max_norm": float(getattr(model, "tangent_max_norm")),
            "residual_mode": getattr(model, "residual_mode"),
            "self_loop_mode": getattr(model, "self_loop_mode"),
            **capacity_audit,
        }

    dataset_signature = _build_dataset_signature(processed_metadata, graph_metadata)
    serialized_optimizer = {
        "name": str(optimizer_config["name"]),
        "lr": float(optimizer_config["lr"]),
    }
    if "weight_decay" in optimizer_config:
        serialized_optimizer["weight_decay"] = float(optimizer_config["weight_decay"])
    return {
        "model": model_name,
        "seed": seed,
        "git_commit": get_git_commit_hash(),
        "status": "initialized",
        "benchmark": {
            "benchmark_id": BENCHMARK_ID,
            "split": BENCHMARK_SPLIT,
            "primary_metric": "macro_f1",
            "early_stopping_metric": trainer_config["monitor_metric"],
            "early_stopping_metric_reason": "macro_f1 oficial sobre 7 clases",
            "benchmark_seeds": BENCHMARK_SEEDS,
            "split_support": split_support,
            "validation_present_classes": validation_contract["present_classes"],
            "validation_missing_classes": validation_contract["missing_classes"],
            "validation_ceiling_fixed7": validation_contract["ceiling_fixed7"],
            "validation_support_by_class": validation_contract["support_by_class"],
            "validation_coverage_complete": validation_contract["coverage_complete"],
        },
        "dataset_signature": dataset_signature,
        "dataset": {
            **dataset_signature,
        },
        "graph_data": {
            "window_seconds": graph_metadata.get("window_seconds"),
            "stride_seconds": graph_metadata.get("stride_seconds"),
            "min_flows": graph_metadata.get("min_flows"),
            "max_flows": graph_metadata.get("max_flows"),
            "serialized_flow_nodes": graph_metadata.get("serialized_flow_nodes"),
            "unique_flow_ids": graph_metadata.get("unique_flow_ids"),
            "retained_flow_ids": graph_metadata.get("retained_flow_ids"),
            "flow_id_fingerprint": graph_metadata.get("flow_id_fingerprint"),
            "flow_id_set_fingerprint": graph_metadata.get("flow_id_set_fingerprint"),
            "edge_attr_dim": graph_metadata.get(
                "edge_attr_dim",
                len(GRAPH_EDGE_ATTR_NAMES),
            ),
            "edge_attr_names": graph_metadata.get(
                "edge_attr_names",
                GRAPH_EDGE_ATTR_NAMES,
            ),
            "edge_semantics": graph_metadata.get(
                "edge_semantics",
                GRAPH_EDGE_SEMANTICS,
            ),
            "edge_attr_storage_dtype": graph_metadata.get("edge_attr_storage_dtype"),
            "precomputed_self_loops": graph_metadata.get("precomputed_self_loops"),
            "gatv2_self_loop_edge_attr": graph_metadata.get("gatv2_self_loop_edge_attr"),
        },
        "paths": {
            "graphs_dir": str(graphs_dir),
            "processed_dir": str(processed_dir),
            "output_dir": str(output_dir),
        },
        "model_config": model_config,
        "training_config": {
            **trainer_config,
            "max_epochs": int(max_epochs),
            "device_request": device_resolution.requested_policy,
            "mps_per_process_memory_fraction": float(
                runtime_policy["mps_per_process_memory_fraction"]
            ),
            "optimizer": serialized_optimizer,
            "scheduler": {"name": "ReduceLROnPlateau", "mode": "max", "patience": 5, "factor": 0.5},
        },
        "runtime_diagnostics": dict(runtime_diagnostics),
        "artifacts": dict(OFFICIAL_SUCCESS_ARTIFACTS),
    }


def _build_runtime_diagnostics(
    *,
    trainer: GraphTrainer,
    device_resolution: DeviceResolution,
    mps_memory_guardrail_applied: bool,
) -> dict[str, Any]:
    """Bloque de diagnósticos runtime de memoria persistido."""
    return {
        **trainer.get_runtime_diagnostics(),
        "device_resolved": str(device_resolution.device),
        "device_reason": device_resolution.reason,
        "mps_available": bool(device_resolution.mps_available),
        "pytorch_enable_mps_fallback": bool(
            device_resolution.pytorch_enable_mps_fallback
        ),
        "mps_memory_guardrail_applied": bool(mps_memory_guardrail_applied),
    }


def _write_metadata(output_dir: Path, payload: dict[str, Any]) -> None:
    """Persiste metadata.json con el estado actual del run."""
    write_json(output_dir / "metadata.json", payload)


def train_graph(
    model_name: str,
    graphs_dir: Path | None = None,
    processed_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = SEED,
    device_policy: str | None = None,
    batch_size: int | None = None,
    batch_budget: int | None = None,
    batch_budget_metric: str | None = None,
    accumulation_steps: int | None = None,
    mps_memory_telemetry: bool | None = None,
    mps_memory_telemetry_interval: int | None = None,
    mps_memory_fraction: float | None = None,
    max_epochs: int = 100,
) -> Path:
    """Entrena un modelo de grafo oficial y persiste sus artefactos."""
    set_seed(seed)
    device_resolution = _resolve_device(model_name, device_policy=device_policy)
    device = device_resolution.device
    runtime_policy = _resolve_graph_runtime_policy(
        model_name,
        batch_size=batch_size,
        batch_budget=batch_budget,
        batch_budget_metric=batch_budget_metric,
        accumulation_steps=accumulation_steps,
        mps_memory_telemetry=mps_memory_telemetry,
        mps_memory_telemetry_interval=mps_memory_telemetry_interval,
        mps_memory_fraction=mps_memory_fraction,
    )
    graphs_dir = Path(graphs_dir or PATHS["DATA_GRAPHS"])
    processed_dir = Path(processed_dir or PATHS["DATA_PROCESSED"])
    output_dir = _resolve_output_dir(model_name, output_dir, seed)
    resolved_max_epochs = _coerce_positive_int("max_epochs", max_epochs)
    assert resolved_max_epochs is not None
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_run_artifacts(output_dir)
    processed_metadata = load_json_file(processed_dir / "metadata.json")
    graph_split_metadata = _load_graph_split_metadata(graphs_dir)
    graph_metadata = graph_split_metadata["train"]
    _log_device_policy(model_name, device_resolution, runtime_policy)
    mps_memory_guardrail_applied = apply_mps_memory_guardrail(
        device,
        float(runtime_policy["mps_per_process_memory_fraction"]),
        log=logger,
    )

    train_loader, val_loader, test_loader = create_graph_dataloaders(
        batch_size=int(runtime_policy["batch_size"]),
        batch_budget_limit=int(runtime_policy["batch_budget_limit"]),
        batch_budget_metric=str(runtime_policy["batch_budget_metric"]),
        data_dir=graphs_dir,
        processed_root=processed_dir,
        seed=seed,
        model_name=model_name,
    )

    reporting_metric = "macro_f1"
    logger.info(
        "Model=%s device=%s batch_size=%d batch_budget=%d(%s) accumulation=%d "
        "effective_batch_size=%d effective_batch_budget=%d seed=%d",
        model_name,
        device,
        runtime_policy["batch_size"],
        runtime_policy["batch_budget_limit"],
        runtime_policy["batch_budget_metric"],
        runtime_policy["accumulation_steps"],
        runtime_policy["effective_batch_size"],
        runtime_policy["effective_batch_budget"],
        seed,
    )
    if model_name == "hagnn":
        logger.info(
            "HAGNN aplica la política runtime oficial CPU-friendly "
            "(micro_batch=%d, budget=%d %s, accumulation=%d)",
            runtime_policy["batch_size"],
            runtime_policy["batch_budget_limit"],
            runtime_policy["batch_budget_metric"],
            runtime_policy["accumulation_steps"],
        )
    if runtime_policy["mps_memory_telemetry_enabled"]:
        logger.info(
            "Telemetría de memoria activa (RSS siempre, MPS cuando aplique; intervalo=%d batches)",
            runtime_policy["mps_memory_telemetry_interval"],
        )

    train_dataset = train_loader.dataset
    input_dim, host_feat_dim = resolve_graph_feature_dims(train_dataset)
    official_resmlp_input_dim = int(
        len(processed_metadata.get("feature_cols", [])) or input_dim
    )
    logger.info(
        "input_dim=%d, host_feat_dim=%d, train_graphs=%d, val_graphs=%d, test_graphs=%d",
        input_dim,
        host_feat_dim,
        len(train_loader.dataset),
        len(val_loader.dataset),
        len(test_loader.dataset),
    )
    split_support = {
        "train": _resolve_graph_split_support(
            "train",
            graph_split_metadata.get("train"),
            train_loader.dataset,
            train_loader,
        ),
        "val": _resolve_graph_split_support(
            "val",
            graph_split_metadata.get("val"),
            val_loader.dataset,
            val_loader,
        ),
        "test": _resolve_graph_split_support(
            "test",
            graph_split_metadata.get("test"),
            test_loader.dataset,
            test_loader,
        ),
    }
    for split_name in ("train", "val", "test"):
        _log_split_support(split_name, split_support[split_name])
    val_label_counts = _resolve_split_label_counts("val", val_loader.dataset, val_loader)
    validation_contract = split_support["val"]
    monitor_metric = _resolve_monitor_metric(val_label_counts)
    logger.info(
        "Contrato de validación: presentes=%s ausentes=%s ceiling_fixed7=%.4f monitor=%s",
        validation_contract["present_classes"],
        validation_contract["missing_classes"],
        validation_contract["ceiling_fixed7"],
        monitor_metric,
    )
    if not validation_contract["coverage_complete"]:
        logger.warning(
            "El split de validación está incompleto: ausentes=%s ceiling_fixed7=%.4f. "
            "El early stopping sigue monitorizando %s para mantenerse alineado con el benchmark.",
            validation_contract["missing_classes"],
            validation_contract["ceiling_fixed7"],
            monitor_metric,
        )

    class_weights = _compute_class_weights(train_dataset, train_loader)
    logger.info("Pesos por clase (sqrt-inv-freq): %s", class_weights)

    model = _build_model(model_name, input_dim, host_feat_dim)
    capacity_audit = _build_capacity_metadata(
        model,
        official_resmlp_trainable_parameters=count_official_resmlp_trainable_parameters(
            input_dim=official_resmlp_input_dim,
            output_dim=NUM_CLASSES,
        ),
    )
    _log_model_capacity(model_name, model, capacity_audit)
    loss_fn = WeightedCrossEntropy(weight=class_weights)
    optimizer, optimizer_config = _build_optimizer(model_name, model)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=5,
        factor=0.5,
    )

    trainer_config = _build_trainer_config(
        model_name,
        output_dir,
        val_label_counts,
        runtime_policy,
    )
    trainer = GraphTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        metrics=MetricsCalculator(num_classes=NUM_CLASSES),
        device=device,
        config=trainer_config,
        scheduler=scheduler,
    )
    runtime_diagnostics = _build_runtime_diagnostics(
        trainer=trainer,
        device_resolution=device_resolution,
        mps_memory_guardrail_applied=mps_memory_guardrail_applied,
    )

    run_metadata = _build_run_metadata(
        model_name=model_name,
        model=model,
        seed=seed,
        graphs_dir=graphs_dir,
        processed_dir=processed_dir,
        output_dir=output_dir,
        processed_metadata=processed_metadata,
        graph_metadata=graph_metadata,
        input_dim=input_dim,
        host_feat_dim=host_feat_dim,
        trainer_config=trainer_config,
        optimizer_config=optimizer_config,
        capacity_audit=capacity_audit,
        max_epochs=resolved_max_epochs,
        split_support=split_support,
        validation_contract=validation_contract,
        device_resolution=device_resolution,
        runtime_policy=runtime_policy,
        runtime_diagnostics=runtime_diagnostics,
    )
    _write_metadata(output_dir, run_metadata)

    t0 = perf_counter()
    try:
        history = trainer.fit(resolved_max_epochs)
    except NonFiniteTrainingError as exc:
        run_metadata["status"] = "nonfinite_failure"
        runtime_diagnostics = _build_runtime_diagnostics(
            trainer=trainer,
            device_resolution=device_resolution,
            mps_memory_guardrail_applied=mps_memory_guardrail_applied,
        )
        run_metadata["runtime_diagnostics"] = runtime_diagnostics
        _write_metadata(output_dir, run_metadata)
        failure_payload = {
            "model": model_name,
            "seed": seed,
            "device_request": device_resolution.requested_policy,
            "device_resolved": str(device_resolution.device),
            "device_reason": device_resolution.reason,
            "batch_size": int(runtime_policy["batch_size"]),
            "max_graphs_per_batch": int(runtime_policy["max_graphs_per_batch"]),
            "batch_budget_metric": str(runtime_policy["batch_budget_metric"]),
            "batch_budget_limit": int(runtime_policy["batch_budget_limit"]),
            "effective_batch_budget": int(runtime_policy["effective_batch_budget"]),
            "accumulation_steps": int(runtime_policy["accumulation_steps"]),
            "max_epochs": int(resolved_max_epochs),
            "status": "nonfinite_failure",
            "error": str(exc),
            "monitor_metric": trainer_config["monitor_metric"],
            "runtime_diagnostics": runtime_diagnostics,
        }
        write_json(output_dir / "failure.json", failure_payload)
        checkpoint_path = output_dir / "best.pt"
        if checkpoint_path.exists():
            checkpoint_path.unlink()
        raise
    training_time = perf_counter() - t0
    total_epochs = len(history)
    best_epoch = trainer._best_epoch
    logger.info(
        "Entrenamiento finalizado: %d epochs en %.1fs (mejor=%d)",
        total_epochs,
        training_time,
        best_epoch,
    )

    checkpoint_path = output_dir / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    split_outputs: dict[str, tuple[dict[str, Any], np.ndarray]] = {
        "val": _evaluate_split(model, val_loader, device),
        "test": _evaluate_split(model, test_loader, device),
    }
    test_metrics, _ = split_outputs["test"]
    logger.info(
        "Métricas test: %s=%.4f, weighted_f1=%.4f, accuracy=%.4f, balanced_accuracy=%.4f",
        reporting_metric,
        test_metrics[reporting_metric],
        test_metrics["weighted_f1"],
        test_metrics["accuracy"],
        test_metrics["balanced_accuracy"],
    )

    best_record = next(
        (record for record in history if record["epoch"] == best_epoch),
        None,
    )

    split_metric_payloads: dict[str, dict[str, Any]] = {}
    for split_name, (split_metrics, split_confusion_matrix) in split_outputs.items():
        metrics_payload: dict[str, Any] = {
            **split_metrics,
            "model": model_name,
            "seed": seed,
            "split": split_name,
            "batch_size": int(runtime_policy["batch_size"]),
            "max_graphs_per_batch": int(runtime_policy["max_graphs_per_batch"]),
            "batch_budget_metric": str(runtime_policy["batch_budget_metric"]),
            "batch_budget_limit": int(runtime_policy["batch_budget_limit"]),
            "accumulation_steps": int(runtime_policy["accumulation_steps"]),
            "effective_batch_size": int(runtime_policy["effective_batch_size"]),
            "effective_batch_budget": int(runtime_policy["effective_batch_budget"]),
            "training_time_s": round(training_time, 2),
            "best_epoch": best_epoch,
            "total_epochs": total_epochs,
            "monitor_metric": trainer.monitor_metric,
            "best_metric_value": trainer._best_metric,
        }
        if best_record is not None:
            metrics_payload["best_val_metric_value"] = best_record[trainer.monitor_metric]

        split_metric_payloads[split_name] = metrics_payload
        write_split_evaluation_artifacts(
            output_dir,
            split_name,
            metrics_payload,
            split_confusion_matrix,
            publish_test_aliases=split_name == "test",
        )

    write_json(output_dir / "history.json", history)

    run_metadata["status"] = "success"
    run_metadata["runtime_diagnostics"] = _build_runtime_diagnostics(
        trainer=trainer,
        device_resolution=device_resolution,
        mps_memory_guardrail_applied=mps_memory_guardrail_applied,
    )
    run_metadata["result_summary"] = {
        "macro_f1": split_metric_payloads["test"]["macro_f1"],
        "weighted_f1": split_metric_payloads["test"]["weighted_f1"],
        "balanced_accuracy": split_metric_payloads["test"]["balanced_accuracy"],
        "accuracy": split_metric_payloads["test"]["accuracy"],
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
    }
    _write_metadata(output_dir, run_metadata)

    if total_epochs >= 2 and (
        not math.isfinite(history[-1]["train_loss"])
        or history[-1]["train_loss"] >= history[0]["train_loss"]
    ):
        logger.warning(
            "train_loss no disminuyó: primero=%.4f, último=%.4f",
            history[0]["train_loss"],
            history[-1]["train_loss"],
        )
    if split_metric_payloads["test"][reporting_metric] < 0.50:
        logger.warning(
            "Test %s=%.4f por debajo del umbral 0.50",
            reporting_metric,
            split_metric_payloads["test"][reporting_metric],
        )

    if model_name == "hagnn" and history and "curvatures" in history[-1]:
        logger.info(
            "Evolución de la curvatura: inicial=%s → final=%s",
            [f"{value:.4f}" for value in history[0].get("curvatures", [])],
            [f"{value:.4f}" for value in history[-1]["curvatures"]],
        )

    return output_dir


def main() -> None:
    """Entrypoint CLI de los baselines de grafo oficiales."""
    parser = argparse.ArgumentParser(
        description="Entrena un baseline de grafo oficial sobre data/graphs",
    )
    parser.add_argument(
        "--model",
        choices=["gatv2", "hagnn"],
        required=True,
        help="Modelo de grafo a entrenar.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Seed del experimento (default: {SEED}).",
    )
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=None,
        help="Directorio con train/val/test/ de grafos.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Directorio con metadata.json del layout tabular procesado.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de salida para metadata/metrics/history/best.pt.",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_POLICY_CHOICES,
        default=None,
        help=(
            "Politica oficial de device por modelo: auto, cpu o mps. "
            "HAGNN en auto usa la ruta segura en CPU sobre Apple Silicon."
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Micro-batch de grafos. Por defecto se resuelve por modelo; "
            "HAGNN usa la politica oficial CPU-friendly (4 grafos, "
            "budget 100000 num_edges, accumulation 8)."
        ),
    )
    parser.add_argument(
        "--batch-budget",
        type=int,
        default=None,
        help=(
            "Presupuesto exacto por micro-batch medido en la metrica elegida. "
            "Por defecto se resuelve por modelo."
        ),
    )
    parser.add_argument(
        "--batch-budget-metric",
        choices=["num_edges", "num_nodes"],
        default=None,
        help=(
            "Metrica exacta para el presupuesto del micro-batch. "
            "Default oficial: num_edges."
        ),
    )
    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=None,
        help="Gradient accumulation para grafos. Por defecto se resuelve por modelo.",
    )
    parser.add_argument(
        "--mps-memory-telemetry",
        action="store_true",
        default=None,
        help=(
            "Activa telemetria de memoria del proceso (RSS) y contadores MPS "
            "cuando aplique."
        ),
    )
    parser.add_argument(
        "--mps-memory-telemetry-interval",
        type=int,
        default=None,
        help="Cada cuantos batches registrar telemetria MPS cuando esta activa.",
    )
    parser.add_argument(
        "--mps-memory-fraction",
        type=float,
        default=None,
        help=(
            "Fraccion oficial de memoria MPS por proceso dentro de (0, 1]. "
            "Default: 0.90."
        ),
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=100,
        help="Maximo de epochs antes de early stopping (default: 100).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    train_graph(
        model_name=args.model,
        graphs_dir=args.graphs_dir,
        processed_dir=args.processed_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        device_policy=args.device,
        batch_size=args.batch_size,
        batch_budget=args.batch_budget,
        batch_budget_metric=args.batch_budget_metric,
        accumulation_steps=args.accumulation_steps,
        mps_memory_telemetry=args.mps_memory_telemetry,
        mps_memory_telemetry_interval=args.mps_memory_telemetry_interval,
        mps_memory_fraction=args.mps_memory_fraction,
        max_epochs=args.max_epochs,
    )


if __name__ == "__main__":
    main()
