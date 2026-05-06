"""Helpers compartidos para los artefactos oficiales de cada run del benchmark."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

__all__ = [
    "EVALUATION_SPLITS",
    "OFFICIAL_SUCCESS_ARTIFACTS",
    "REQUIRED_SUCCESS_ARTIFACTS",
    "STALE_RUN_ARTIFACTS",
    "cleanup_run_artifacts",
    "extract_f1_per_class",
    "load_json_file",
    "make_json_serializable",
    "resolve_requested_seeds",
    "resolve_split_artifact_names",
    "validate_success_run_artifacts",
    "write_split_evaluation_artifacts",
    "write_json",
]


EVALUATION_SPLITS: tuple[str, ...] = ("val", "test")
OFFICIAL_SUCCESS_ARTIFACTS: dict[str, str] = {
    "metadata": "metadata.json",
    "metrics": "metrics.json",
    "f1_per_class": "f1_per_class.json",
    "confusion_matrix": "confusion_matrix.npy",
    "history": "history.json",
    "best_checkpoint": "best.pt",
    "val_metrics": "val_metrics.json",
    "val_f1_per_class": "val_f1_per_class.json",
    "val_confusion_matrix": "val_confusion_matrix.npy",
    "test_metrics": "test_metrics.json",
    "test_f1_per_class": "test_f1_per_class.json",
    "test_confusion_matrix": "test_confusion_matrix.npy",
}
REQUIRED_SUCCESS_ARTIFACTS: tuple[str, ...] = tuple(OFFICIAL_SUCCESS_ARTIFACTS.values())
STALE_RUN_ARTIFACTS: tuple[str, ...] = (
    "failure.json",
    "config.json",
    "best_model.pt",
)
_REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "model",
    "seed",
    "split",
    "macro_f1",
    "macro_f1_present",
    "weighted_f1",
    "balanced_accuracy",
    "accuracy",
    "present_classes",
    "missing_classes",
    "support_by_class",
    "ceiling_fixed7",
)
_REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "model",
    "seed",
    "benchmark",
    "dataset_signature",
    "model_config",
    "training_config",
    "artifacts",
)


def make_json_serializable(obj: object) -> object:
    """Convierte recursivamente objetos comunes a tipos serializables en JSON."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(key): make_json_serializable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_json_serializable(value) for value in obj]
    return obj


def resolve_requested_seeds(
    *,
    seeds: Sequence[int] | None = None,
    repetitions: int | None = None,
    default_seeds: Sequence[int] | None = None,
    allow_all_available: bool = False,
) -> list[int] | None:
    """Resuelve la selección canónica de seeds para los entrypoints del benchmark.

    Si ``allow_all_available=True`` y ni ``seeds`` ni ``repetitions`` se
    proporcionan, devuelve ``None`` para que el llamante descubra los runs en disco.
    """
    if seeds is not None and repetitions is not None:
        raise ValueError("Usa o bien seeds o bien repetitions, no ambos")

    if repetitions is not None:
        if default_seeds is None:
            raise ValueError("default_seeds es obligatorio cuando se pasa repetitions")
        if repetitions <= 0:
            raise ValueError(f"repetitions debe ser > 0, recibido {repetitions}")
        if repetitions > len(default_seeds):
            raise ValueError(
                f"repetitions={repetitions} excede las seeds disponibles "
                f"({len(default_seeds)})"
            )
        return list(default_seeds[:repetitions])

    if seeds is None:
        if allow_all_available:
            return None
        if default_seeds is None:
            raise ValueError("default_seeds es obligatorio cuando se omite seeds")
        return list(default_seeds)

    if not seeds:
        raise ValueError("seeds no puede estar vacío")

    resolved: list[int] = []
    seen: set[int] = set()
    for seed in seeds:
        if seed in seen:
            raise ValueError(f"Seed duplicada: {seed}")
        seen.add(seed)
        resolved.append(int(seed))
    return resolved


def write_json(path: Path, payload: Any) -> None:
    """Escribe un fichero JSON con formato estable."""
    with open(path, "w") as file_obj:
        json.dump(make_json_serializable(payload), file_obj, indent=2)


def resolve_split_artifact_names(split_name: str) -> dict[str, str]:
    """Nombres canónicos de artefactos para un split de evaluación."""
    if not isinstance(split_name, str) or not split_name:
        raise ValueError(f"split_name debe ser una cadena no vacía, recibido {split_name!r}")

    return {
        "metrics": f"{split_name}_metrics.json",
        "f1_per_class": f"{split_name}_f1_per_class.json",
        "confusion_matrix": f"{split_name}_confusion_matrix.npy",
    }


def load_json_file(path: Path) -> dict[str, Any]:
    """Carga un objeto JSON desde disco."""
    if not path.exists():
        raise FileNotFoundError(f"Fichero JSON no encontrado: {path}")
    with open(path) as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Se esperaba un objeto JSON en {path}, recibido {type(payload).__name__}")
    return payload


def _load_json_list(path: Path) -> list[Any]:
    if not path.exists():
        raise FileNotFoundError(f"Fichero JSON no encontrado: {path}")
    with open(path) as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, list):
        raise ValueError(f"Se esperaba un array JSON en {path}, recibido {type(payload).__name__}")
    return payload


def cleanup_run_artifacts(output_dir: Path) -> None:
    """Elimina artefactos obsoletos antes de iniciar un run nuevo."""
    for name in (*REQUIRED_SUCCESS_ARTIFACTS, *STALE_RUN_ARTIFACTS):
        artifact_path = output_dir / name
        if artifact_path.exists():
            artifact_path.unlink()


def extract_f1_per_class(metrics: dict[str, Any]) -> dict[str, float]:
    """Extrae y normaliza el diccionario ``f1_per_class`` de las métricas."""
    raw_payload = metrics.get("f1_per_class")
    if not isinstance(raw_payload, dict):
        raise ValueError("falta f1_per_class en el payload de métricas")

    normalized: dict[str, float] = {}
    for key, value in raw_payload.items():
        if not isinstance(value, (int, float)):
            raise ValueError(f"Valor f1_per_class inválido para clase {key!r}: {value!r}")
        normalized[str(key)] = float(value)
    if not normalized:
        raise ValueError("f1_per_class no puede estar vacío")
    return normalized


def write_split_evaluation_artifacts(
    output_dir: Path,
    split_name: str,
    metrics: dict[str, Any],
    confusion_matrix: np.ndarray,
    *,
    publish_test_aliases: bool = False,
) -> None:
    """Persiste el triplete metrics/F1/confusion_matrix de un split."""
    artifact_names = resolve_split_artifact_names(split_name)
    f1_per_class = extract_f1_per_class(metrics)

    write_json(output_dir / artifact_names["metrics"], metrics)
    write_json(output_dir / artifact_names["f1_per_class"], f1_per_class)
    np.save(output_dir / artifact_names["confusion_matrix"], confusion_matrix)

    if publish_test_aliases:
        write_json(output_dir / "metrics.json", metrics)
        write_json(output_dir / "f1_per_class.json", f1_per_class)
        np.save(output_dir / "confusion_matrix.npy", confusion_matrix)


def _validate_required_keys(
    payload: dict[str, Any],
    required_keys: tuple[str, ...],
    path: Path,
) -> None:
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"{path.name} inválido en {path.parent}: faltan claves {missing}")


def _validate_model_and_seed(
    payload: dict[str, Any],
    *,
    model_name: str,
    seed: int,
    path: Path,
) -> None:
    if payload.get("model") != model_name:
        raise ValueError(
            f"{path.name} inválido en {path.parent}: model={payload.get('model')!r} "
            f"!= {model_name!r}"
        )
    if payload.get("seed") != seed:
        raise ValueError(
            f"{path.name} inválido en {path.parent}: seed={payload.get('seed')!r} != {seed}"
        )


def _validate_split_name(
    payload: dict[str, Any],
    *,
    split_name: str,
    path: Path,
) -> None:
    if payload.get("split") != split_name:
        raise ValueError(
            f"{path.name} inválido en {path.parent}: split={payload.get('split')!r} "
            f"!= {split_name!r}"
        )


def _validate_run_dir_contents(run_dir: Path) -> None:
    """Rechaza directorios de run con entradas inesperadas o legacy."""
    expected_entries = set(REQUIRED_SUCCESS_ARTIFACTS)
    actual_entries = {child.name for child in run_dir.iterdir()}
    unexpected_entries = sorted(actual_entries - expected_entries)
    if unexpected_entries:
        raise ValueError(
            f"Run inválido en {run_dir}: entradas inesperadas {unexpected_entries}"
        )


def _validate_artifacts_manifest(
    artifacts: dict[str, Any],
    *,
    run_dir: Path,
) -> None:
    """El manifest de artefactos del metadata debe coincidir con el contrato oficial."""
    if artifacts != OFFICIAL_SUCCESS_ARTIFACTS:
        raise ValueError(
            f"metadata.json inválido en {run_dir}: el manifest de artefactos debe "
            "coincidir exactamente con el contrato oficial"
        )


def validate_success_run_artifacts(
    run_dir: Path,
    *,
    model_name: str,
    seed: int,
    num_classes: int,
) -> dict[str, Any]:
    """Valida y carga los artefactos oficiales de éxito para un run."""
    if not run_dir.exists() or not run_dir.is_dir():
        raise FileNotFoundError(f"Directorio de run no encontrado: {run_dir}")

    for artifact_name in REQUIRED_SUCCESS_ARTIFACTS:
        artifact_path = run_dir / artifact_name
        if not artifact_path.exists():
            raise FileNotFoundError(f"Falta {artifact_name} en {run_dir}")
    _validate_run_dir_contents(run_dir)

    metrics_path = run_dir / "metrics.json"
    metadata_path = run_dir / "metadata.json"
    history_path = run_dir / "history.json"
    f1_per_class_path = run_dir / "f1_per_class.json"
    confusion_matrix_path = run_dir / "confusion_matrix.npy"

    metrics = load_json_file(metrics_path)
    metadata = load_json_file(metadata_path)
    history = _load_json_list(history_path)
    f1_per_class = load_json_file(f1_per_class_path)

    _validate_required_keys(metrics, _REQUIRED_METRIC_KEYS, metrics_path)
    _validate_required_keys(metadata, _REQUIRED_METADATA_KEYS, metadata_path)
    _validate_model_and_seed(metrics, model_name=model_name, seed=seed, path=metrics_path)
    _validate_model_and_seed(metadata, model_name=model_name, seed=seed, path=metadata_path)
    _validate_split_name(metrics, split_name="test", path=metrics_path)
    if metadata.get("status") != "success":
        raise ValueError(
            f"metadata.json inválido en {run_dir}: status={metadata.get('status')!r} "
            "!= 'success'"
        )

    normalized_f1 = extract_f1_per_class({"f1_per_class": f1_per_class})
    if len(normalized_f1) != num_classes:
        raise ValueError(
            f"f1_per_class.json inválido en {run_dir}: se esperaban {num_classes} clases, "
            f"recibido {len(normalized_f1)}"
        )
    metrics_f1 = extract_f1_per_class(metrics)
    if metrics_f1 != normalized_f1:
        raise ValueError(
            f"Run inválido en {run_dir}: metrics.json y f1_per_class.json no coinciden"
        )

    confusion_matrix = np.load(confusion_matrix_path, allow_pickle=False)
    expected_shape = (num_classes, num_classes)
    if confusion_matrix.shape != expected_shape:
        raise ValueError(
            f"confusion_matrix.npy inválido en {run_dir}: shape={confusion_matrix.shape}, "
            f"esperado={expected_shape}"
        )

    split_artifacts: dict[str, dict[str, Any]] = {}
    for split_name in EVALUATION_SPLITS:
        artifact_names = resolve_split_artifact_names(split_name)
        split_metrics_path = run_dir / artifact_names["metrics"]
        split_f1_path = run_dir / artifact_names["f1_per_class"]
        split_confusion_matrix_path = run_dir / artifact_names["confusion_matrix"]

        split_metrics = load_json_file(split_metrics_path)
        split_f1_per_class = load_json_file(split_f1_path)
        split_confusion_matrix = np.load(split_confusion_matrix_path, allow_pickle=False)

        _validate_required_keys(split_metrics, _REQUIRED_METRIC_KEYS, split_metrics_path)
        _validate_model_and_seed(
            split_metrics,
            model_name=model_name,
            seed=seed,
            path=split_metrics_path,
        )
        _validate_split_name(split_metrics, split_name=split_name, path=split_metrics_path)

        normalized_split_f1 = extract_f1_per_class({"f1_per_class": split_f1_per_class})
        if len(normalized_split_f1) != num_classes:
            raise ValueError(
                f"{split_f1_path.name} inválido en {run_dir}: se esperaban {num_classes} clases, "
                f"recibido {len(normalized_split_f1)}"
            )
        split_metrics_f1 = extract_f1_per_class(split_metrics)
        if split_metrics_f1 != normalized_split_f1:
            raise ValueError(
                f"Run inválido en {run_dir}: {split_metrics_path.name} y "
                f"{split_f1_path.name} no coinciden"
            )
        if split_confusion_matrix.shape != expected_shape:
            raise ValueError(
                f"{split_confusion_matrix_path.name} inválido en {run_dir}: "
                f"shape={split_confusion_matrix.shape}, esperado={expected_shape}"
            )
        split_artifacts[split_name] = {
            "metrics": split_metrics,
            "f1_per_class": normalized_split_f1,
            "confusion_matrix_shape": split_confusion_matrix.shape,
        }

    if split_artifacts["test"]["metrics"] != metrics:
        raise ValueError(
            f"Run inválido en {run_dir}: metrics.json y test_metrics.json no coinciden"
        )
    if split_artifacts["test"]["f1_per_class"] != normalized_f1:
        raise ValueError(
            f"Run inválido en {run_dir}: f1_per_class.json y test_f1_per_class.json no coinciden"
        )
    if not np.array_equal(confusion_matrix, np.load(run_dir / "test_confusion_matrix.npy", allow_pickle=False)):
        raise ValueError(
            f"Run inválido en {run_dir}: confusion_matrix.npy y "
            "test_confusion_matrix.npy no coinciden"
        )

    artifacts = metadata.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(f"metadata.json inválido en {run_dir}: artifacts debe ser un dict")
    _validate_artifacts_manifest(artifacts, run_dir=run_dir)
    if not history:
        raise ValueError(f"history.json inválido en {run_dir}: history no puede estar vacío")

    return {
        "metrics": metrics,
        "metadata": metadata,
        "history": history,
        "f1_per_class": normalized_f1,
        "confusion_matrix_shape": confusion_matrix.shape,
        "split_artifacts": split_artifacts,
    }
