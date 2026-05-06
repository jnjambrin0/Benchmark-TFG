"""Entrena el baseline tabular oficial sobre el layout plano procesado."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BENCHMARK_ID,
    BENCHMARK_SPLIT,
    BENCHMARK_SEEDS,
    DATASET_ID,
    DATASET_VERSION,
    DEVICE_POLICY_CHOICES,
    NUM_CLASSES,
    PATHS,
    SEED,
    TABULAR_BATCH_SIZE,
    TABULAR_MODEL_DEFAULTS,
    TABULAR_TRAINING_DEFAULTS,
)
from src.data import create_dataloaders
from src.models import MLP
from src.training import (
    MetricsCalculator,
    NonFiniteTrainingError,
    Trainer,
    WeightedCrossEntropy,
    compute_class_weights,
    resolve_validation_monitor_metric,
    summarize_split_support,
)
from src.utils.device import DeviceResolution, resolve_model_device
from src.utils.reproducibility import get_git_commit_hash, set_seed
from src.utils.run_artifacts import (
    OFFICIAL_SUCCESS_ARTIFACTS,
    cleanup_run_artifacts,
    write_split_evaluation_artifacts,
    write_json,
)

logger = logging.getLogger(__name__)

__all__ = ["train_tabular", "main"]


def _log_device_policy(model_name: str, device_resolution: DeviceResolution) -> None:
    """Resumen explícito de la política de device para el entrenamiento tabular."""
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


def _compute_confusion_matrix(
    model: torch.nn.Module,
    loader: object,
    device: torch.device,
) -> np.ndarray:
    """Recoge predicciones del loader y devuelve la matriz de confusión."""
    from sklearn.metrics import confusion_matrix

    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for features, labels in loader:
            logits = model(features.to(device))
            all_preds.append(logits.argmax(dim=1).cpu())
            all_labels.append(labels.cpu())

    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    return confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))


def _evaluate_split(
    model: torch.nn.Module,
    loader: object,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evalúa un split a partir de su matriz de confusión."""
    confusion_matrix = _compute_confusion_matrix(model, loader, device)
    metrics = MetricsCalculator(num_classes=NUM_CLASSES).compute_from_confusion_matrix(
        confusion_matrix
    )
    return metrics, confusion_matrix


def _resolve_monitor_metric(val_label_counts: list[int]) -> str:
    """Métrica efectiva de monitor de validación del baseline oficial."""
    return resolve_validation_monitor_metric(val_label_counts, num_classes=NUM_CLASSES)


def _resolve_val_label_counts(val_loader: object) -> list[int]:
    """Conteos de labels en validación a partir del dataset ya construido."""
    labels = torch.as_tensor(val_loader.dataset.labels, dtype=torch.long).detach().cpu()
    return torch.bincount(labels, minlength=NUM_CLASSES).tolist()


def _resolve_split_label_counts(loader: object) -> list[int]:
    """Conteos por clase de longitud fija desde un loader tabular."""
    labels = torch.as_tensor(loader.dataset.labels, dtype=torch.long).detach().cpu()
    return torch.bincount(labels, minlength=NUM_CLASSES).tolist()


def _resolve_tabular_split_support(
    split_name: str,
    loader: object,
    processed_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Diagnóstico de soporte del split desde metadata o etiquetas del loader."""
    metadata_support = processed_metadata.get("split_support")
    if isinstance(metadata_support, dict) and split_name in metadata_support:
        summary = dict(metadata_support[split_name])
        summary.setdefault("coverage_complete", not bool(summary.get("missing_classes", [])))
        summary.setdefault("num_rows", len(loader.dataset))
        return summary

    return summarize_split_support(
        _resolve_split_label_counts(loader),
        num_rows=len(loader.dataset),
    )


def _log_split_support(split_name: str, split_support: dict[str, Any]) -> None:
    """Resumen compacto del soporte de un split."""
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
    """Directorio de salida para el run tabular."""
    if output_dir is not None:
        return Path(output_dir)
    return PATHS["RESULTS"] / model_name / f"seed_{seed}"


def _load_processed_metadata(data_dir: Path) -> dict[str, Any]:
    """Carga el metadata.json del layout procesado."""
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.json no encontrado en {data_dir}")
    with open(metadata_path) as file_obj:
        return json.load(file_obj)


def _compute_train_class_weights(data_dir: Path) -> torch.Tensor:
    """Pesos por clase calculados sobre el parquet de train con flow_id persistente."""
    train_df = pd.read_parquet(data_dir / "train.parquet", columns=["label_group", "flow_id"])
    labels = torch.tensor(train_df["label_group"].to_numpy(dtype=np.int64), dtype=torch.long)
    flow_ids = torch.tensor(train_df["flow_id"].to_numpy(dtype=np.int64), dtype=torch.long)
    return compute_class_weights(labels, NUM_CLASSES, flow_ids=flow_ids)


def _build_model(model_name: str, input_dim: int) -> torch.nn.Module:
    """Instancia el modelo tabular solicitado."""
    if model_name != "mlp":
        raise ValueError(f"Modelo tabular no soportado: {model_name}")

    return MLP(
        input_dim=input_dim,
        output_dim=NUM_CLASSES,
        hidden_dim=int(TABULAR_MODEL_DEFAULTS["hidden_dim"]),
        num_blocks=int(TABULAR_MODEL_DEFAULTS["num_blocks"]),
        dropout=float(TABULAR_MODEL_DEFAULTS["dropout"]),
    )


def _build_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    """Optimizador oficial del baseline tabular."""
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(TABULAR_TRAINING_DEFAULTS["lr"]),
        weight_decay=float(TABULAR_TRAINING_DEFAULTS["weight_decay"]),
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
    """Scheduler de learning rate oficial del baseline tabular."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=int(TABULAR_TRAINING_DEFAULTS["scheduler_patience"]),
        factor=float(TABULAR_TRAINING_DEFAULTS["scheduler_factor"]),
    )


def _build_trainer_config(output_dir: Path, val_label_counts: list[int]) -> dict[str, Any]:
    """Config del Trainer para el baseline tabular oficial."""
    return {
        "patience": int(TABULAR_TRAINING_DEFAULTS["patience"]),
        "monitor_metric": _resolve_monitor_metric(val_label_counts),
        "checkpoint_dir": output_dir,
        "max_grad_norm": float(TABULAR_TRAINING_DEFAULTS["max_grad_norm"]),
        "fail_on_nonfinite": bool(TABULAR_TRAINING_DEFAULTS["fail_on_nonfinite"]),
    }


def _extract_model_config(model: torch.nn.Module) -> dict[str, Any]:
    """Extrae la configuración efectiva del ResMLP a partir del modelo instanciado."""
    if not isinstance(model, MLP):
        return {"name": model.__class__.__name__}

    return {
        "name": "mlp",
        "architecture": "resmlp",
        "input_dim": model.input_dim,
        "output_dim": model.output_dim,
        "hidden_dim": model.hidden_dim,
        "num_blocks": model.num_blocks,
        "dropout": model.dropout_prob,
        "activation": "GELU",
        "normalization": "LayerNorm",
        "residual": True,
        "num_classes": NUM_CLASSES,
    }


def _build_dataset_signature(
    processed_metadata: dict[str, Any],
    split_rows: dict[str, int],
) -> dict[str, Any]:
    """Firma canónica del dataset para un run tabular."""
    return {
        "dataset_id": processed_metadata.get("dataset_id") or DATASET_ID,
        "dataset_version": processed_metadata.get("dataset_version") or DATASET_VERSION,
        "fit_split": processed_metadata.get("fit_split") or "train",
        "train_flow_count": processed_metadata.get("train_flow_count") or split_rows["train"],
        "train_flow_id_fingerprint": processed_metadata.get("train_flow_id_fingerprint"),
    }


def _build_run_metadata(
    model_name: str,
    seed: int,
    data_dir: Path,
    output_dir: Path,
    processed_metadata: dict[str, Any],
    model: torch.nn.Module,
    trainer_config: dict[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    class_weights: torch.Tensor,
    device_resolution: DeviceResolution,
    batch_size: int,
    split_rows: dict[str, int],
    split_support: dict[str, dict[str, Any]],
    validation_contract: dict[str, Any],
) -> dict[str, Any]:
    """Payload canónico de metadata para un experimento tabular."""
    feature_cols = processed_metadata.get("feature_cols") or []
    optimizer_group = optimizer.param_groups[0]
    optimizer_defaults = optimizer.defaults
    dataset_signature = _build_dataset_signature(processed_metadata, split_rows)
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
            "feature_count": len(feature_cols),
            "feature_cols": feature_cols,
            "num_rows": split_rows,
        },
        "paths": {
            "data_dir": str(data_dir),
            "output_dir": str(output_dir),
        },
        "model_config": _extract_model_config(model),
        "training_config": {
            **trainer_config,
            "device_request": device_resolution.requested_policy,
            "device_resolved": str(device_resolution.device),
            "device_reason": device_resolution.reason,
            "mps_available": bool(device_resolution.mps_available),
            "pytorch_enable_mps_fallback": bool(
                device_resolution.pytorch_enable_mps_fallback
            ),
            "batch_size": batch_size,
            "max_epochs": int(TABULAR_TRAINING_DEFAULTS["max_epochs"]),
            "class_weights": class_weights.cpu().tolist(),
            "optimizer": {
                "name": optimizer.__class__.__name__,
                "lr": optimizer_defaults.get("lr", optimizer_group["lr"]),
                "final_lr": optimizer_group["lr"],
                "weight_decay": optimizer_defaults.get(
                    "weight_decay",
                    optimizer_group.get("weight_decay", 0.0),
                ),
            },
            "scheduler": {
                "name": scheduler.__class__.__name__,
                "mode": scheduler.mode,
                "patience": scheduler.patience,
                "factor": scheduler.factor,
            },
        },
        "artifacts": dict(OFFICIAL_SUCCESS_ARTIFACTS),
    }


def _write_metadata(output_dir: Path, payload: dict[str, Any]) -> None:
    """Persiste metadata.json con el estado actual del run."""
    write_json(output_dir / "metadata.json", payload)


def train_tabular(
    model_name: str = "mlp",
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    seed: int = SEED,
    device_policy: str | None = None,
    batch_size: int = TABULAR_BATCH_SIZE,
) -> Path:
    """Entrena el baseline tabular oficial y persiste sus artefactos."""
    if batch_size <= 0:
        raise ValueError(f"batch_size debe ser > 0, recibido {batch_size}")

    set_seed(seed)
    device_resolution = resolve_model_device(model_name, device_policy)
    device = device_resolution.device
    data_dir = Path(data_dir or PATHS["DATA_PROCESSED"])
    output_dir = _resolve_output_dir(model_name, output_dir, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleanup_run_artifacts(output_dir)
    processed_metadata = _load_processed_metadata(data_dir)

    reporting_metric = "macro_f1"
    _log_device_policy(model_name, device_resolution)
    logger.info("Model: %s (seed=%d, batch_size=%d)", model_name, seed, batch_size)

    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        device=device,
        mmap=True,
        seed=seed,
    )

    split_rows = {
        "train": len(train_loader.dataset),
        "val": len(val_loader.dataset),
        "test": len(test_loader.dataset),
    }
    input_dim = train_loader.dataset.features.shape[1]
    logger.info(
        "input_dim=%d, train=%d, val=%d, test=%d",
        input_dim,
        split_rows["train"],
        split_rows["val"],
        split_rows["test"],
    )
    split_support = {
        "train": _resolve_tabular_split_support("train", train_loader, processed_metadata),
        "val": _resolve_tabular_split_support("val", val_loader, processed_metadata),
        "test": _resolve_tabular_split_support("test", test_loader, processed_metadata),
    }
    for split_name in ("train", "val", "test"):
        _log_split_support(split_name, split_support[split_name])
    val_label_counts = _resolve_val_label_counts(val_loader)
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

    class_weights = _compute_train_class_weights(data_dir)
    logger.info("Pesos por clase (sqrt-inv-freq): %s", class_weights)

    model = _build_model(model_name, input_dim)
    loss_fn = WeightedCrossEntropy(weight=class_weights)
    optimizer = _build_optimizer(model)
    scheduler = _build_scheduler(optimizer)
    trainer_config = _build_trainer_config(output_dir, val_label_counts)

    trainer = Trainer(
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

    run_metadata = _build_run_metadata(
        model_name=model_name,
        seed=seed,
        data_dir=data_dir,
        output_dir=output_dir,
        processed_metadata=processed_metadata,
        model=model,
        trainer_config=trainer_config,
        optimizer=optimizer,
        scheduler=scheduler,
        class_weights=class_weights,
        device_resolution=device_resolution,
        batch_size=batch_size,
        split_rows=split_rows,
        split_support=split_support,
        validation_contract=validation_contract,
    )
    _write_metadata(output_dir, run_metadata)

    t0 = perf_counter()
    try:
        history = trainer.fit(int(TABULAR_TRAINING_DEFAULTS["max_epochs"]))
    except NonFiniteTrainingError as exc:
        run_metadata["status"] = "nonfinite_failure"
        _write_metadata(output_dir, run_metadata)
        failure_payload = {
            "model": model_name,
            "seed": seed,
            "device_request": device_resolution.requested_policy,
            "device_resolved": str(device_resolution.device),
            "device_reason": device_resolution.reason,
            "batch_size": batch_size,
            "status": "nonfinite_failure",
            "error": str(exc),
            "monitor_metric": trainer_config["monitor_metric"],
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
            "batch_size": batch_size,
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
    run_metadata["result_summary"] = {
        "macro_f1": split_metric_payloads["test"]["macro_f1"],
        "weighted_f1": split_metric_payloads["test"]["weighted_f1"],
        "balanced_accuracy": split_metric_payloads["test"]["balanced_accuracy"],
        "accuracy": split_metric_payloads["test"]["accuracy"],
        "best_epoch": best_epoch,
        "total_epochs": total_epochs,
    }
    _write_metadata(output_dir, run_metadata)

    if total_epochs >= 2 and history[-1]["train_loss"] >= history[0]["train_loss"]:
        logger.warning(
            "train_loss no disminuyó: primero=%.4f, último=%.4f",
            history[0]["train_loss"],
            history[-1]["train_loss"],
        )
    if split_metric_payloads["test"][reporting_metric] < 0.80:
        logger.warning(
            "Test %s=%.4f por debajo del umbral 0.80",
            reporting_metric,
            split_metric_payloads["test"][reporting_metric],
        )

    return output_dir


def main() -> None:
    """Entrypoint CLI del baseline tabular oficial."""
    parser = argparse.ArgumentParser(
        description="Entrena el baseline tabular oficial sobre el layout plano",
    )
    parser.add_argument(
        "--model",
        choices=["mlp"],
        default="mlp",
        help="Modelo tabular a entrenar (default: mlp).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help=f"Seed del experimento (default: {SEED}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TABULAR_BATCH_SIZE,
        help=f"Batch size tabular oficial (default: {TABULAR_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_POLICY_CHOICES,
        default=None,
        help="Politica oficial de device: auto, cpu o mps.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directorio con train/val/test.parquet + metadata.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directorio de salida para metadata/history/metrics/best.pt.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    train_tabular(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        device_policy=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
