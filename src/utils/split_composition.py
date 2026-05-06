"""Artefactos oficiales de composición de splits del benchmark."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import NUM_CLASSES
from src.utils.run_artifacts import load_json_file, write_json
from src.utils.split_contract import summarize_split_support

OFFICIAL_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS: dict[str, str] = {
    "table": "split_composition.parquet",
    "summary_json": "split_composition_summary.json",
    "summary_md": "split_composition_summary.md",
}
VERSIONED_SPLIT_EVIDENCE_ARTIFACTS: dict[str, str] = {
    "summary_json": "split_composition_summary.json",
    "summary_md": "split_composition_summary.md",
}
_REQUIRED_SPLIT_SUPPORT_KEYS: tuple[str, ...] = (
    "present_classes",
    "missing_classes",
    "support_by_class",
    "coverage_complete",
    "ceiling_fixed7",
    "num_rows",
    "days",
)
_REQUIRED_SUMMARY_KEYS: tuple[str, ...] = (
    "benchmark_id",
    "dataset_id",
    "dataset_version",
    "eval_strategy",
    "validation_policy",
    "attack_group_mapping",
    "rows_total",
    "splits",
    "window_audit",
    "aggregate",
)
_REQUIRED_TABLE_COLUMNS: tuple[str, ...] = (
    "split",
    "class_id",
    "class_name",
    "support",
    "present",
    "split_num_rows",
    "coverage_complete",
    "ceiling_fixed7",
)

__all__ = [
    "OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS",
    "OFFICIAL_SPLIT_NAMES",
    "VERSIONED_SPLIT_EVIDENCE_ARTIFACTS",
    "build_split_composition_summary",
    "compare_split_support_records",
    "compare_split_support_maps",
    "load_split_composition_summary",
    "publish_versioned_split_evidence",
    "render_split_composition_markdown",
    "validate_split_composition_artifacts",
    "validate_split_composition_artifacts_against_processed_splits",
    "write_split_composition_artifacts",
]


def _ensure_dict(
    payload: Any,
    *,
    context: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{context} debe ser un objeto/dict JSON, recibido {type(payload).__name__}")
    return dict(payload)


def _normalize_class_id_list(
    class_ids: Any,
    *,
    field_name: str,
    num_classes: int = NUM_CLASSES,
) -> list[int]:
    """Valida y normaliza una lista ordenada de class ids."""
    if not isinstance(class_ids, list):
        raise ValueError(f"{field_name} debe ser una lista, recibido {type(class_ids).__name__}")

    normalized: list[int] = []
    seen: set[int] = set()
    for raw_value in class_ids:
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, np.integer)):
            raise ValueError(f"{field_name} debe contener enteros, recibido {raw_value!r}")
        class_id = int(raw_value)
        if class_id < 0 or class_id >= num_classes:
            raise ValueError(
                f"{field_name} contiene class id fuera de rango {class_id}; "
                f"se esperaba 0 <= id < {num_classes}"
            )
        if class_id in seen:
            raise ValueError(f"{field_name} contiene class id duplicado {class_id}")
        seen.add(class_id)
        normalized.append(class_id)
    return normalized


def _normalize_support_by_class(
    support_by_class: Any,
    *,
    num_classes: int = NUM_CLASSES,
) -> dict[str, int]:
    """Valida y normaliza el mapping support_by_class de longitud fija."""
    mapping = _ensure_dict(support_by_class, context="support_by_class")
    normalized: dict[str, int] = {}
    for class_id in range(num_classes):
        key = str(class_id)
        if key not in mapping and class_id not in mapping:
            raise ValueError(
                "support_by_class debe contener todas las clases 0.."
                f"{num_classes - 1}; falta {key!r}"
            )
        raw_value = mapping.get(key, mapping.get(class_id))
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, np.integer)):
            raise ValueError(
                f"support_by_class[{key!r}] debe ser un entero no negativo, recibido {raw_value!r}"
            )
        value = int(raw_value)
        if value < 0:
            raise ValueError(f"support_by_class[{key!r}] debe ser no negativo")
        normalized[key] = value

    unexpected_keys = sorted(
        str(key) for key in mapping if str(key) not in {str(class_id) for class_id in range(num_classes)}
    )
    if unexpected_keys:
        raise ValueError(f"support_by_class contiene claves de clase inesperadas: {unexpected_keys}")
    return normalized


def _normalize_days(days: Any, *, split_name: str) -> list[str]:
    if not isinstance(days, list):
        raise ValueError(
            f"split_support[{split_name!r}]['days'] debe ser una lista, recibido {type(days).__name__}"
        )
    return sorted({str(day) for day in days})


def _window_overlap_pairs() -> tuple[tuple[str, str], ...]:
    return (("train", "val"), ("train", "test"), ("val", "test"))


def _window_pair_key(left: str, right: str) -> str:
    return f"{left}__{right}"


def normalize_split_support(
    split_name: str,
    split_support: Mapping[str, Any],
    *,
    num_classes: int = NUM_CLASSES,
) -> dict[str, Any]:
    """Valida y normaliza el payload de soporte de un split."""
    payload = _ensure_dict(split_support, context=f"split_support[{split_name!r}]")
    missing_keys = [key for key in _REQUIRED_SPLIT_SUPPORT_KEYS if key not in payload]
    if missing_keys:
        raise ValueError(
            f"split_support[{split_name!r}] no incluye las claves requeridas: {missing_keys}"
        )

    normalized_support = _normalize_support_by_class(
        payload["support_by_class"],
        num_classes=num_classes,
    )
    normalized_present = _normalize_class_id_list(
        payload["present_classes"],
        field_name=f"split_support[{split_name!r}]['present_classes']",
        num_classes=num_classes,
    )
    normalized_missing = _normalize_class_id_list(
        payload["missing_classes"],
        field_name=f"split_support[{split_name!r}]['missing_classes']",
        num_classes=num_classes,
    )
    normalized_days = _normalize_days(payload["days"], split_name=split_name)

    derived_present = [
        class_id
        for class_id in range(num_classes)
        if normalized_support[str(class_id)] > 0
    ]
    derived_missing = [
        class_id for class_id in range(num_classes) if class_id not in derived_present
    ]
    if normalized_present != derived_present:
        raise ValueError(
            f"split_support[{split_name!r}] present_classes={normalized_present} "
            f"no coincide con el derivado de support_by_class {derived_present}"
        )
    if normalized_missing != derived_missing:
        raise ValueError(
            f"split_support[{split_name!r}] missing_classes={normalized_missing} "
            f"no coincide con el derivado de support_by_class {derived_missing}"
        )

    if isinstance(payload["coverage_complete"], np.bool_):
        coverage_complete = bool(payload["coverage_complete"])
    elif isinstance(payload["coverage_complete"], bool):
        coverage_complete = payload["coverage_complete"]
    else:
        raise ValueError(
            f"split_support[{split_name!r}]['coverage_complete'] debe ser bool"
        )
    derived_coverage_complete = not bool(derived_missing)
    if coverage_complete != derived_coverage_complete:
        raise ValueError(
            f"split_support[{split_name!r}] coverage_complete={coverage_complete} "
            f"no coincide con el derivado {derived_coverage_complete}"
        )

    if isinstance(payload["num_rows"], bool) or not isinstance(
        payload["num_rows"], (int, np.integer)
    ):
        raise ValueError(f"split_support[{split_name!r}]['num_rows'] debe ser entero")
    num_rows = int(payload["num_rows"])
    if num_rows < 0:
        raise ValueError(f"split_support[{split_name!r}]['num_rows'] debe ser no negativo")
    derived_num_rows = int(sum(normalized_support.values()))
    if num_rows != derived_num_rows:
        raise ValueError(
            f"split_support[{split_name!r}] num_rows={num_rows} "
            f"no coincide con la suma de soportes {derived_num_rows}"
        )

    if isinstance(payload["ceiling_fixed7"], bool) or not isinstance(
        payload["ceiling_fixed7"], (int, float, np.floating)
    ):
        raise ValueError(
            f"split_support[{split_name!r}]['ceiling_fixed7'] debe ser numérico"
        )
    ceiling_fixed7 = float(payload["ceiling_fixed7"])
    derived_ceiling = (
        float(len(derived_present) / num_classes) if derived_num_rows > 0 else 0.0
    )
    if not math.isclose(ceiling_fixed7, derived_ceiling, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"split_support[{split_name!r}] ceiling_fixed7={ceiling_fixed7} "
            f"no coincide con el derivado {derived_ceiling}"
        )

    return {
        "present_classes": normalized_present,
        "missing_classes": normalized_missing,
        "support_by_class": normalized_support,
        "coverage_complete": coverage_complete,
        "ceiling_fixed7": ceiling_fixed7,
        "num_rows": num_rows,
        "days": normalized_days,
    }


def normalize_split_support_map(
    split_support_map: Mapping[str, Mapping[str, Any]],
    *,
    expected_splits: Sequence[str] = OFFICIAL_SPLIT_NAMES,
    num_classes: int = NUM_CLASSES,
) -> dict[str, dict[str, Any]]:
    """Valida y normaliza el mapa canónico train/val/test."""
    payload = _ensure_dict(split_support_map, context="split_support")
    expected = list(expected_splits)
    missing_splits = [split_name for split_name in expected if split_name not in payload]
    extra_splits = [split_name for split_name in payload if split_name not in expected]
    if missing_splits or extra_splits:
        problems: list[str] = []
        if missing_splits:
            problems.append(f"faltan {missing_splits}")
        if extra_splits:
            problems.append(f"sobran {sorted(extra_splits)}")
        raise ValueError("split_support debe contener exactamente train/val/test; " + ", ".join(problems))

    return {
        split_name: normalize_split_support(
            split_name,
            payload[split_name],
            num_classes=num_classes,
        )
        for split_name in expected
    }


def _normalize_attack_group_mapping(
    attack_group_mapping: Any,
    *,
    num_classes: int = NUM_CLASSES,
) -> dict[str, str]:
    """Normaliza el mapping class-id → class-name."""
    mapping = _ensure_dict(attack_group_mapping, context="attack_group_mapping")
    normalized: dict[str, str] = {}
    for class_id in range(num_classes):
        key = str(class_id)
        if key not in mapping and class_id not in mapping:
            raise ValueError(f"attack_group_mapping no incluye la clase {key!r}")
        value = mapping.get(key, mapping.get(class_id))
        if not isinstance(value, str) or not value:
            raise ValueError(f"attack_group_mapping[{key!r}] debe ser cadena no vacía")
        normalized[key] = value
    return normalized


def _normalize_window_audit(
    window_audit: Any,
    *,
    expected_splits: Sequence[str] = OFFICIAL_SPLIT_NAMES,
) -> dict[str, Any]:
    """Valida y normaliza el payload del window audit."""
    payload = _ensure_dict(window_audit, context="window_audit")
    required_keys = (
        "window_column",
        "window_key_definition",
        "splits",
        "pairwise_overlaps",
        "all_pairwise_overlaps_zero",
    )
    missing_keys = [key for key in required_keys if key not in payload]
    if missing_keys:
        raise ValueError(f"window_audit no incluye las claves requeridas: {missing_keys}")

    window_column = payload["window_column"]
    if not isinstance(window_column, str) or not window_column:
        raise ValueError("window_audit['window_column'] debe ser cadena no vacía")
    window_key_definition = payload["window_key_definition"]
    if not isinstance(window_key_definition, str) or not window_key_definition:
        raise ValueError("window_audit['window_key_definition'] debe ser cadena no vacía")

    split_payload = _ensure_dict(payload["splits"], context="window_audit['splits']")
    normalized_splits: dict[str, dict[str, Any]] = {}
    missing_splits = [split_name for split_name in expected_splits if split_name not in split_payload]
    extra_splits = [split_name for split_name in split_payload if split_name not in expected_splits]
    if missing_splits or extra_splits:
        problems: list[str] = []
        if missing_splits:
            problems.append(f"faltan {missing_splits}")
        if extra_splits:
            problems.append(f"sobran {sorted(extra_splits)}")
        raise ValueError("window_audit['splits'] debe contener exactamente train/val/test; " + ", ".join(problems))

    for split_name in expected_splits:
        split_entry = _ensure_dict(
            split_payload[split_name],
            context=f"window_audit['splits'][{split_name!r}]",
        )
        required_split_keys = ("unique_windows", "window_key_fingerprint")
        missing_split_keys = [key for key in required_split_keys if key not in split_entry]
        if missing_split_keys:
            raise ValueError(
                f"window_audit['splits'][{split_name!r}] no incluye {missing_split_keys}"
            )
        unique_windows = split_entry["unique_windows"]
        if isinstance(unique_windows, bool) or not isinstance(unique_windows, (int, np.integer)):
            raise ValueError(
                f"window_audit['splits'][{split_name!r}]['unique_windows'] debe ser entero"
            )
        if int(unique_windows) < 0:
            raise ValueError(
                f"window_audit['splits'][{split_name!r}]['unique_windows'] debe ser no negativo"
            )
        fingerprint = split_entry["window_key_fingerprint"]
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError(
                f"window_audit['splits'][{split_name!r}]['window_key_fingerprint'] debe ser cadena no vacía"
            )
        normalized_splits[split_name] = {
            "unique_windows": int(unique_windows),
            "window_key_fingerprint": fingerprint,
        }

    pairwise_payload = _ensure_dict(
        payload["pairwise_overlaps"],
        context="window_audit['pairwise_overlaps']",
    )
    normalized_overlaps: dict[str, dict[str, Any]] = {}
    expected_pairs = [_window_pair_key(left, right) for left, right in _window_overlap_pairs()]
    missing_pairs = [pair_key for pair_key in expected_pairs if pair_key not in pairwise_payload]
    extra_pairs = [pair_key for pair_key in pairwise_payload if pair_key not in expected_pairs]
    if missing_pairs or extra_pairs:
        problems = []
        if missing_pairs:
            problems.append(f"faltan {missing_pairs}")
        if extra_pairs:
            problems.append(f"sobran {sorted(extra_pairs)}")
        raise ValueError(
            "window_audit['pairwise_overlaps'] debe contener exactamente las parejas canónicas; "
            + ", ".join(problems)
        )

    for pair_key in expected_pairs:
        pair_entry = _ensure_dict(
            pairwise_payload[pair_key],
            context=f"window_audit['pairwise_overlaps'][{pair_key!r}]",
        )
        required_pair_keys = ("overlap_windows", "overlap_free")
        missing_pair_keys = [key for key in required_pair_keys if key not in pair_entry]
        if missing_pair_keys:
            raise ValueError(
                f"window_audit['pairwise_overlaps'][{pair_key!r}] no incluye {missing_pair_keys}"
            )
        overlap_windows = pair_entry["overlap_windows"]
        if isinstance(overlap_windows, bool) or not isinstance(overlap_windows, (int, np.integer)):
            raise ValueError(
                f"window_audit['pairwise_overlaps'][{pair_key!r}]['overlap_windows'] debe ser entero"
            )
        overlap_free = pair_entry["overlap_free"]
        if isinstance(overlap_free, np.bool_):
            overlap_free = bool(overlap_free)
        elif not isinstance(overlap_free, bool):
            raise ValueError(
                f"window_audit['pairwise_overlaps'][{pair_key!r}]['overlap_free'] debe ser bool"
            )
        derived_overlap_free = int(overlap_windows) == 0
        if bool(overlap_free) != derived_overlap_free:
            raise ValueError(
                f"window_audit['pairwise_overlaps'][{pair_key!r}] overlap_free={overlap_free} "
                f"no coincide con overlap_windows={overlap_windows}"
            )
        normalized_overlaps[pair_key] = {
            "overlap_windows": int(overlap_windows),
            "overlap_free": bool(overlap_free),
        }

    all_pairwise_overlaps_zero = payload["all_pairwise_overlaps_zero"]
    if isinstance(all_pairwise_overlaps_zero, np.bool_):
        all_pairwise_overlaps_zero = bool(all_pairwise_overlaps_zero)
    elif not isinstance(all_pairwise_overlaps_zero, bool):
        raise ValueError("window_audit['all_pairwise_overlaps_zero'] debe ser bool")
    derived_all_pairwise_overlaps_zero = all(
        pair_entry["overlap_free"] for pair_entry in normalized_overlaps.values()
    )
    if all_pairwise_overlaps_zero != derived_all_pairwise_overlaps_zero:
        raise ValueError(
            "window_audit['all_pairwise_overlaps_zero'] no coincide con los pairwise overlaps"
        )

    return {
        "window_column": window_column,
        "window_key_definition": window_key_definition,
        "splits": normalized_splits,
        "pairwise_overlaps": normalized_overlaps,
        "all_pairwise_overlaps_zero": all_pairwise_overlaps_zero,
    }


def build_split_composition_summary(
    *,
    benchmark_id: str,
    dataset_id: str,
    dataset_version: str,
    eval_strategy: str,
    validation_policy: Mapping[str, Any],
    attack_group_mapping: Mapping[str, Any],
    split_support: Mapping[str, Mapping[str, Any]],
    window_audit: Mapping[str, Any],
) -> dict[str, Any]:
    """Construye el payload oficial de resumen de composición de splits."""
    if not isinstance(benchmark_id, str) or not benchmark_id:
        raise ValueError("benchmark_id debe ser cadena no vacía")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("dataset_id debe ser cadena no vacía")
    if not isinstance(dataset_version, str) or not dataset_version:
        raise ValueError("dataset_version debe ser cadena no vacía")
    if not isinstance(eval_strategy, str) or not eval_strategy:
        raise ValueError("eval_strategy debe ser cadena no vacía")

    normalized_validation_policy = _ensure_dict(
        validation_policy,
        context="validation_policy",
    )
    normalized_mapping = _normalize_attack_group_mapping(attack_group_mapping)
    normalized_split_support = normalize_split_support_map(split_support)
    normalized_window_audit = _normalize_window_audit(window_audit)

    rows_total = int(
        sum(
            normalized_split_support[split_name]["num_rows"]
            for split_name in OFFICIAL_SPLIT_NAMES
        )
    )
    missing_by_split = {
        split_name: normalized_split_support[split_name]["missing_classes"]
        for split_name in OFFICIAL_SPLIT_NAMES
        if normalized_split_support[split_name]["missing_classes"]
    }
    present_union = sorted(
        {
            class_id
            for split_name in OFFICIAL_SPLIT_NAMES
            for class_id in normalized_split_support[split_name]["present_classes"]
        }
    )
    missing_union = sorted(
        {
            class_id
            for split_name in OFFICIAL_SPLIT_NAMES
            for class_id in normalized_split_support[split_name]["missing_classes"]
        }
    )

    return {
        "benchmark_id": benchmark_id,
        "dataset_id": dataset_id,
        "dataset_version": dataset_version,
        "eval_strategy": eval_strategy,
        "validation_policy": normalized_validation_policy,
        "attack_group_mapping": normalized_mapping,
        "rows_total": rows_total,
        "splits": normalized_split_support,
        "window_audit": normalized_window_audit,
        "aggregate": {
            "all_splits_coverage_complete": all(
                normalized_split_support[split_name]["coverage_complete"]
                for split_name in OFFICIAL_SPLIT_NAMES
            ),
            "splits_with_missing_classes": missing_by_split,
            "missing_classes_union": missing_union,
            "present_classes_union": present_union,
        },
    }


def _build_split_composition_rows(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expande el resumen en filas (split × clase)."""
    payload = _ensure_dict(summary, context="resumen de composición de splits")
    split_support = normalize_split_support_map(payload["splits"])
    attack_group_mapping = _normalize_attack_group_mapping(payload["attack_group_mapping"])

    rows: list[dict[str, Any]] = []
    for split_name in OFFICIAL_SPLIT_NAMES:
        split_payload = split_support[split_name]
        for class_id in range(NUM_CLASSES):
            rows.append(
                {
                    "split": split_name,
                    "class_id": class_id,
                    "class_name": attack_group_mapping[str(class_id)],
                    "support": int(split_payload["support_by_class"][str(class_id)]),
                    "present": bool(class_id in split_payload["present_classes"]),
                    "split_num_rows": int(split_payload["num_rows"]),
                    "coverage_complete": bool(split_payload["coverage_complete"]),
                    "ceiling_fixed7": float(split_payload["ceiling_fixed7"]),
                }
            )
    return rows


def _validate_summary_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Valida el resumen JSON oficial y devuelve una copia canónica."""
    summary = _ensure_dict(payload, context="resumen de composición de splits")
    missing_keys = [key for key in _REQUIRED_SUMMARY_KEYS if key not in summary]
    if missing_keys:
        raise ValueError(
            f"al resumen de composición de splits le faltan claves requeridas: {missing_keys}"
        )

    normalized = build_split_composition_summary(
        benchmark_id=summary["benchmark_id"],
        dataset_id=summary["dataset_id"],
        dataset_version=summary["dataset_version"],
        eval_strategy=summary["eval_strategy"],
        validation_policy=summary["validation_policy"],
        attack_group_mapping=summary["attack_group_mapping"],
        split_support=summary["splits"],
        window_audit=summary["window_audit"],
    )
    if summary["rows_total"] != normalized["rows_total"]:
        raise ValueError(
            f"resumen de splits rows_total={summary['rows_total']} "
            f"no coincide con el derivado {normalized['rows_total']}"
        )

    aggregate = _ensure_dict(summary["aggregate"], context="aggregate")
    if aggregate != normalized["aggregate"]:
        raise ValueError("el bloque aggregate del resumen de splits es inconsistente")

    return normalized


def _table_frame_from_rows(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame.from_records(rows, columns=list(_REQUIRED_TABLE_COLUMNS))
    if frame.empty:
        raise ValueError("la tabla de composición de splits no puede estar vacía")
    return frame.sort_values(["split", "class_id"], ignore_index=True)


def _normalize_table_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Normaliza una tabla cargada para comparación estricta."""
    missing_columns = [column for column in _REQUIRED_TABLE_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"a la tabla de composición de splits le faltan columnas: {missing_columns}"
        )

    normalized = frame.loc[:, list(_REQUIRED_TABLE_COLUMNS)].copy()
    normalized["split"] = normalized["split"].astype(str)
    normalized["class_id"] = normalized["class_id"].astype(np.int64)
    normalized["class_name"] = normalized["class_name"].astype(str)
    normalized["support"] = normalized["support"].astype(np.int64)
    normalized["present"] = normalized["present"].astype(bool)
    normalized["split_num_rows"] = normalized["split_num_rows"].astype(np.int64)
    normalized["coverage_complete"] = normalized["coverage_complete"].astype(bool)
    normalized["ceiling_fixed7"] = normalized["ceiling_fixed7"].astype(float)
    return normalized.sort_values(["split", "class_id"], ignore_index=True)


def render_split_composition_markdown(summary: Mapping[str, Any]) -> str:
    """Renderiza el resumen de composición de splits en Markdown legible."""
    payload = _validate_summary_payload(summary)
    split_support = payload["splits"]
    attack_group_mapping = payload["attack_group_mapping"]
    validation_policy = payload["validation_policy"]
    window_audit = payload["window_audit"]
    aggregate = payload["aggregate"]

    lines = [
        "# Resumen de composición de splits",
        "",
        f"- Benchmark: `{payload['benchmark_id']}`",
        f"- Dataset: `{payload['dataset_id']}` `{payload['dataset_version']}`",
        f"- Estrategia de evaluación: `{payload['eval_strategy']}`",
    ]
    policy_name = validation_policy.get("name")
    if isinstance(policy_name, str) and policy_name:
        policy_bits = [f"`{policy_name}`"]
        window_column = validation_policy.get("window_column")
        if isinstance(window_column, str) and window_column:
            policy_bits.append(f"columna de ventana `{window_column}`")
        window_seconds = validation_policy.get("window_seconds")
        if isinstance(window_seconds, (int, float)) and not isinstance(window_seconds, bool):
            policy_bits.append(f"{int(window_seconds)} s")
        temporal_invariant = validation_policy.get("temporal_invariant")
        if isinstance(temporal_invariant, str) and temporal_invariant:
            policy_bits.append(f"invariante `{temporal_invariant}`")
        lines.append("- Política de validación: " + ", ".join(policy_bits))

    if aggregate["all_splits_coverage_complete"]:
        lines.extend(
            [
                "- Cobertura: todos los splits oficiales cubren las 7 clases del benchmark.",
                "",
            ]
        )
    else:
        missing_chunks = [
            f"`{split_name}`={missing_classes}"
            for split_name, missing_classes in aggregate["splits_with_missing_classes"].items()
        ]
        lines.extend(
            [
                "- Cobertura: AVISO, faltan clases.",
                "- Clases ausentes por split: " + ", ".join(missing_chunks),
                "",
            ]
        )

    lines.extend(
        [
            "## Tamaños de splits",
            "",
            "| Split | Filas | Clases presentes | Clases ausentes | Cobertura completa | Días |",
            "| --- | ---: | --- | --- | --- | --- |",
        ]
    )
    for split_name in OFFICIAL_SPLIT_NAMES:
        split_payload = split_support[split_name]
        lines.append(
            "| {split} | {rows} | {present} | {missing} | {coverage} | {days} |".format(
                split=split_name,
                rows=split_payload["num_rows"],
                present=", ".join(str(class_id) for class_id in split_payload["present_classes"]) or "-",
                missing=", ".join(str(class_id) for class_id in split_payload["missing_classes"]) or "-",
                coverage="sí" if split_payload["coverage_complete"] else "no",
                days=", ".join(split_payload["days"]) or "-",
            )
        )

    lines.extend(
        [
            "",
            "## Auditoría de ventanas",
            "",
            f"- Columna de ventana: `{window_audit['window_column']}`",
            f"- Definición de la clave de ventana: `{window_audit['window_key_definition']}`",
            f"- Sin solapamientos por pares: {'sí' if window_audit['all_pairwise_overlaps_zero'] else 'no'}",
            "",
            "| Split | Ventanas únicas | Huella de la clave de ventana |",
            "| --- | ---: | --- |",
        ]
    )
    for split_name in OFFICIAL_SPLIT_NAMES:
        split_window_payload = window_audit["splits"][split_name]
        lines.append(
            "| {split} | {unique_windows} | `{fingerprint}` |".format(
                split=split_name,
                unique_windows=split_window_payload["unique_windows"],
                fingerprint=split_window_payload["window_key_fingerprint"],
            )
        )

    lines.extend(
        [
            "",
            "| Par | Ventanas solapadas | Sin solapamiento |",
            "| --- | ---: | --- |",
        ]
    )
    for left_split, right_split in _window_overlap_pairs():
        pair_key = _window_pair_key(left_split, right_split)
        pair_payload = window_audit["pairwise_overlaps"][pair_key]
        lines.append(
            "| {pair} | {overlap_windows} | {overlap_free} |".format(
                pair=pair_key,
                overlap_windows=pair_payload["overlap_windows"],
                overlap_free="sí" if pair_payload["overlap_free"] else "no",
            )
        )

    lines.extend(
        [
            "",
            "## Soporte por clase",
            "",
            "| ID clase | Nombre clase | Train | Val | Test |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for class_id in range(NUM_CLASSES):
        lines.append(
            "| {class_id} | {class_name} | {train} | {val} | {test} |".format(
                class_id=class_id,
                class_name=attack_group_mapping[str(class_id)],
                train=split_support["train"]["support_by_class"][str(class_id)],
                val=split_support["val"]["support_by_class"][str(class_id)],
                test=split_support["test"]["support_by_class"][str(class_id)],
            )
        )

    return "\n".join(lines) + "\n"


def compare_split_support_maps(
    expected_split_support: Mapping[str, Mapping[str, Any]],
    actual_split_support: Mapping[str, Mapping[str, Any]],
    *,
    context: str,
) -> dict[str, dict[str, Any]]:
    """Exige igualdad exacta entre dos mapas canónicos de soporte por split."""
    expected = normalize_split_support_map(expected_split_support)
    actual = normalize_split_support_map(actual_split_support)
    for split_name in OFFICIAL_SPLIT_NAMES:
        if actual[split_name] != expected[split_name]:
            raise ValueError(
                f"Diferencia de composición en split={split_name} en {context}: "
                f"esperado {expected[split_name]} pero recibido {actual[split_name]}"
            )
    return actual


def compare_split_support_records(
    split_name: str,
    expected_split_support: Mapping[str, Any],
    actual_split_support: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    """Exige igualdad exacta entre dos payloads de soporte de un split."""
    expected = normalize_split_support(split_name, expected_split_support)
    actual = normalize_split_support(split_name, actual_split_support)
    if actual != expected:
        raise ValueError(
            f"Diferencia de composición en split={split_name} en {context}: "
            f"esperado {expected} pero recibido {actual}"
        )
    return actual


def _hash_window_keys(window_keys: set[tuple[str, int]]) -> str:
    """Fingerprint estable a partir de las claves canónicas de ventana del split."""
    hasher = hashlib.sha256()
    for day_name, timestamp_ns in sorted(window_keys):
        hasher.update(f"{day_name}\t{timestamp_ns}\n".encode("utf-8"))
    return hasher.hexdigest()


def _resolve_window_column_name(
    validation_policy: Mapping[str, Any],
) -> str:
    window_column = validation_policy.get("window_column")
    if not isinstance(window_column, str) or not window_column:
        raise ValueError("validation_policy['window_column'] debe ser cadena no vacía")
    return window_column


def _collect_window_keys(
    split_frame: pd.DataFrame,
    *,
    split_name: str,
    window_column: str,
) -> set[tuple[str, int]]:
    """Conjunto de claves canónicas ``(day, graph_window_start)``."""
    if "day" not in split_frame.columns:
        raise ValueError(f"{split_name}.parquet no tiene la columna requerida 'day'")
    if window_column not in split_frame.columns:
        raise ValueError(
            f"{split_name}.parquet no tiene la columna canónica de ventana {window_column!r}"
        )

    day_values = split_frame["day"].astype(str).tolist()
    window_values = pd.to_datetime(split_frame[window_column], errors="raise")
    return {
        (day_name, int(timestamp_ns))
        for day_name, timestamp_ns in zip(
            day_values,
            window_values.astype("int64").tolist(),
            strict=False,
        )
    }


def compute_window_audit_from_processed_splits(
    processed_dir: Path | str,
    *,
    validation_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Calcula el window audit a partir de los splits parquet vivos."""
    processed_dir = Path(processed_dir)
    window_column = _resolve_window_column_name(validation_policy)
    split_window_keys: dict[str, set[tuple[str, int]]] = {}

    for split_name in OFFICIAL_SPLIT_NAMES:
        split_path = processed_dir / f"{split_name}.parquet"
        if not split_path.exists():
            raise FileNotFoundError(f"Parquet del split no encontrado: {split_path}")
        split_frame = pd.read_parquet(split_path, columns=["day", window_column])
        split_window_keys[split_name] = _collect_window_keys(
            split_frame,
            split_name=split_name,
            window_column=window_column,
        )

    pairwise_overlaps: dict[str, dict[str, Any]] = {}
    for left_split, right_split in _window_overlap_pairs():
        pair_key = _window_pair_key(left_split, right_split)
        overlap_windows = len(split_window_keys[left_split] & split_window_keys[right_split])
        pairwise_overlaps[pair_key] = {
            "overlap_windows": int(overlap_windows),
            "overlap_free": overlap_windows == 0,
        }

    return _normalize_window_audit(
        {
            "window_column": window_column,
            "window_key_definition": f"(day, {window_column})",
            "splits": {
                split_name: {
                    "unique_windows": len(split_window_keys[split_name]),
                    "window_key_fingerprint": _hash_window_keys(split_window_keys[split_name]),
                }
                for split_name in OFFICIAL_SPLIT_NAMES
            },
            "pairwise_overlaps": pairwise_overlaps,
            "all_pairwise_overlaps_zero": all(
                pair_payload["overlap_free"] for pair_payload in pairwise_overlaps.values()
            ),
        }
    )


def _load_metadata_context(processed_dir: Path) -> dict[str, Any]:
    """Carga el contexto requerido del metadata.json del directorio procesado."""
    metadata = load_json_file(processed_dir / "metadata.json")
    required = (
        "benchmark_id",
        "dataset_id",
        "dataset_version",
        "eval_strategy",
        "validation_policy",
        "attack_group_mapping",
        "split_support",
        "split_composition_artifacts",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise ValueError(
            f"metadata procesado inválido en {processed_dir}: faltan claves {missing}"
        )
    artifacts = _ensure_dict(
        metadata["split_composition_artifacts"],
        context="metadata['split_composition_artifacts']",
    )
    if artifacts != OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS:
        raise ValueError(
            f"metadata procesado inválido en {processed_dir}: split_composition_artifacts "
            f"debe ser exactamente {OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS}, recibido {artifacts}"
        )
    return metadata


def write_split_composition_artifacts(
    output_dir: Path | str,
    *,
    benchmark_id: str,
    dataset_id: str,
    dataset_version: str,
    eval_strategy: str,
    validation_policy: Mapping[str, Any],
    attack_group_mapping: Mapping[str, Any],
    split_support: Mapping[str, Mapping[str, Any]],
    window_audit: Mapping[str, Any] | None = None,
    include_table: bool = True,
) -> dict[str, str]:
    """Escribe los artefactos oficiales de composición de splits en un directorio."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_window_audit = (
        compute_window_audit_from_processed_splits(
            output_dir,
            validation_policy=validation_policy,
        )
        if window_audit is None
        else _normalize_window_audit(window_audit)
    )

    summary = build_split_composition_summary(
        benchmark_id=benchmark_id,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        eval_strategy=eval_strategy,
        validation_policy=validation_policy,
        attack_group_mapping=attack_group_mapping,
        split_support=split_support,
        window_audit=resolved_window_audit,
    )
    markdown = render_split_composition_markdown(summary)
    if include_table:
        table_frame = _table_frame_from_rows(_build_split_composition_rows(summary))
        table_frame.to_parquet(
            output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["table"],
            index=False,
        )
        write_json(
            output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_json"],
            summary,
        )
        (output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_md"]).write_text(markdown)
        return dict(OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS)

    write_json(output_dir / VERSIONED_SPLIT_EVIDENCE_ARTIFACTS["summary_json"], summary)
    (output_dir / VERSIONED_SPLIT_EVIDENCE_ARTIFACTS["summary_md"]).write_text(markdown)
    return dict(VERSIONED_SPLIT_EVIDENCE_ARTIFACTS)


def publish_versioned_split_evidence(
    output_dir: Path | str,
    *,
    summary: Mapping[str, Any],
) -> dict[str, str]:
    """Publica la evidencia versionada (JSON+Markdown) desde un summary canónico."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_summary = _validate_summary_payload(summary)
    write_json(output_dir / VERSIONED_SPLIT_EVIDENCE_ARTIFACTS["summary_json"], normalized_summary)
    (output_dir / VERSIONED_SPLIT_EVIDENCE_ARTIFACTS["summary_md"]).write_text(
        render_split_composition_markdown(normalized_summary)
    )
    return dict(VERSIONED_SPLIT_EVIDENCE_ARTIFACTS)


def _build_expected_summary_from_metadata(
    processed_dir: Path,
    *,
    split_support: Mapping[str, Mapping[str, Any]] | None = None,
    window_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = _load_metadata_context(processed_dir)
    effective_split_support = (
        split_support if split_support is not None else metadata["split_support"]
    )
    if split_support is not None:
        compare_split_support_maps(
            metadata["split_support"],
            split_support,
            context=f"{processed_dir} metadata vs split_support esperado",
        )
    effective_window_audit = (
        window_audit
        if window_audit is not None
        else compute_window_audit_from_processed_splits(
            processed_dir,
            validation_policy=metadata["validation_policy"],
        )
    )
    return build_split_composition_summary(
        benchmark_id=metadata["benchmark_id"],
        dataset_id=metadata["dataset_id"],
        dataset_version=metadata["dataset_version"],
        eval_strategy=metadata["eval_strategy"],
        validation_policy=metadata["validation_policy"],
        attack_group_mapping=metadata["attack_group_mapping"],
        split_support=effective_split_support,
        window_audit=effective_window_audit,
    )


def load_split_composition_summary(
    processed_dir: Path | str,
) -> dict[str, Any]:
    """Carga y valida el resumen oficial de composición de splits."""
    processed_dir = Path(processed_dir)
    validate_result = validate_split_composition_artifacts_against_processed_splits(processed_dir)
    return validate_result["summary"]


def validate_split_composition_artifacts(
    processed_dir: Path | str,
    *,
    expected_split_support: Mapping[str, Mapping[str, Any]] | None = None,
    expected_window_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Valida los artefactos de composición contra el metadata procesado."""
    processed_dir = Path(processed_dir)
    _load_metadata_context(processed_dir)
    expected_summary = _build_expected_summary_from_metadata(
        processed_dir,
        split_support=expected_split_support,
        window_audit=expected_window_audit,
    )

    artifact_paths = {
        key: processed_dir / filename
        for key, filename in OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS.items()
    }
    for key, path in artifact_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Falta el artefacto oficial '{key}' en {path}"
            )

    loaded_summary = _validate_summary_payload(load_json_file(artifact_paths["summary_json"]))
    if loaded_summary != expected_summary:
        raise ValueError(
            f"El resumen en {artifact_paths['summary_json']} no coincide "
            "con el metadata procesado"
        )

    loaded_table = _normalize_table_frame(pd.read_parquet(artifact_paths["table"]))
    expected_table = _table_frame_from_rows(_build_split_composition_rows(expected_summary))
    if not loaded_table.equals(expected_table):
        raise ValueError(
            f"La tabla en {artifact_paths['table']} no coincide con el resumen oficial"
        )

    loaded_markdown = artifact_paths["summary_md"].read_text()
    expected_markdown = render_split_composition_markdown(expected_summary)
    if loaded_markdown != expected_markdown:
        raise ValueError(
            f"El markdown en {artifact_paths['summary_md']} no coincide con el resumen oficial"
        )

    return {
        "summary": expected_summary,
        "table": expected_table,
        "paths": artifact_paths,
    }


def _compute_split_support_from_processed_splits(processed_dir: Path) -> dict[str, dict[str, Any]]:
    """Recalcula el soporte por clase a partir de los parquet materializados."""
    split_support: dict[str, dict[str, Any]] = {}
    for split_name in OFFICIAL_SPLIT_NAMES:
        split_path = processed_dir / f"{split_name}.parquet"
        if not split_path.exists():
            raise FileNotFoundError(f"Parquet del split no encontrado: {split_path}")
        split_frame = pd.read_parquet(split_path, columns=["label_group", "day"])
        if "label_group" not in split_frame.columns:
            raise ValueError(f"{split_path} no tiene la columna 'label_group'")
        if "day" not in split_frame.columns:
            raise ValueError(f"{split_path} no tiene la columna 'day'")
        label_values = split_frame["label_group"].to_numpy(dtype=np.int64, copy=False)
        if label_values.size == 0:
            label_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        else:
            if (label_values < 0).any() or (label_values >= NUM_CLASSES).any():
                raise ValueError(
                    f"{split_path} contiene valores de label_group fuera de 0..{NUM_CLASSES - 1}"
                )
            label_counts = np.bincount(label_values, minlength=NUM_CLASSES)
        split_support[split_name] = summarize_split_support(
            label_counts,
            num_rows=len(split_frame),
            days=split_frame["day"].astype(str).tolist(),
        )
    return normalize_split_support_map(split_support)


def validate_split_composition_artifacts_against_processed_splits(
    processed_dir: Path | str,
    *,
    expected_split_support: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Valida los artefactos oficiales contra los splits parquet materializados."""
    processed_dir = Path(processed_dir)
    metadata = _load_metadata_context(processed_dir)
    actual_split_support = _compute_split_support_from_processed_splits(processed_dir)
    actual_window_audit = compute_window_audit_from_processed_splits(
        processed_dir,
        validation_policy=metadata["validation_policy"],
    )
    if expected_split_support is not None:
        compare_split_support_maps(
            expected_split_support,
            actual_split_support,
            context=f"{processed_dir} parquets vs split_support esperado",
        )
    validate_result = validate_split_composition_artifacts(
        processed_dir,
        expected_split_support=actual_split_support,
        expected_window_audit=actual_window_audit,
    )
    return {
        **validate_result,
        "split_support": actual_split_support,
        "window_audit": actual_window_audit,
    }
