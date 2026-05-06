"""Prepara el layout tabular plano oficial del benchmark.

Lee los CSVs raw día a día, aplica limpieza, encoding, feature selection,
split E1 y normalización fit-on-train. El resultado canónico queda en:

- data/processed/train.parquet
- data/processed/val.parquet
- data/processed/test.parquet
- data/processed/metadata.json

No deja artefactos públicos legacy (`by_day/`, `metadata_clean.json`, `e1/`).
"""

import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_DAYS,
    ATTACK_GROUP_NAMES,
    BENCHMARK_ID,
    BENCHMARK_SEEDS,
    BENCHMARK_SPLIT,
    CORRELATION_THRESHOLD,
    DATASET_ID,
    DATASET_VERSION,
    E1_DAY_SPLIT,
    E1_INTRA_DAY,
    E1_VAL_RATIO,
    FEATURE_COLS,
    GRAPH_WINDOW_ANCHOR_POLICY,
    GRAPH_WINDOW_COLUMN,
    LABEL_COL,
    LABEL_TO_GROUP,
    PATHS,
    SEED,
    SKEW_THRESHOLD,
    WINDOW_SIZE_SECONDS,
)
from src.data.flow_identity import compose_flow_id
from src.data.loader import extract_date_from_filename, load_single_csv
from src.data.preprocessing import (
    accumulate_feature_stats,
    accumulate_train_stats,
    attach_graph_window_start,
    apply_normalization,
    compute_feature_selection,
    compute_norm_params,
    encode_attack_groups,
    init_feature_stats,
    init_train_stats,
    remove_inf_and_nan_rows,
    split_e1_day,
)
from src.utils.split_composition import (
    OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS,
    publish_versioned_split_evidence,
    validate_split_composition_artifacts_against_processed_splits,
    write_split_composition_artifacts,
)
from src.utils.split_contract import summarize_split_support
from src.utils.reproducibility import set_seed

logger = logging.getLogger(__name__)

STATS_CHUNK: int = 500_000
_PUBLIC_SPLITS: tuple[str, ...] = ("train", "val", "test")
DEFAULT_PUBLISHED_EVIDENCE_DIR: Path = PROJECT_ROOT / "docs" / "official_evidence"
_FLAT_LAYOUT_FILES: tuple[str, ...] = (
    "train.parquet",
    "val.parquet",
    "test.parquet",
    "metadata.json",
    OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["table"],
    OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_json"],
    OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_md"],
)

__all__ = ["prepare_data", "main"]


def _discover_csv_files(data_raw: Path) -> list[Path]:
    """Lista los CSVs esperados ordenados cronológicamente."""
    expected_days = set(ALL_DAYS)
    all_csv_files = sorted(
        data_raw.glob("*.csv"),
        key=lambda path: extract_date_from_filename(path.name),
    )
    if not all_csv_files:
        raise ValueError(f"No hay ficheros CSV en {data_raw}")

    csv_files = [path for path in all_csv_files if path.stem in expected_days]
    skipped = [path.name for path in all_csv_files if path.stem not in expected_days]
    if skipped:
        logger.warning("CSVs ignorados (no en ALL_DAYS): %s", skipped)

    found_days = {path.stem for path in csv_files}
    missing_days = expected_days - found_days
    if missing_days:
        raise ValueError(
            f"Faltan CSVs para días esperados: {sorted(missing_days)}. "
            f"Disponibles: {sorted(found_days)}"
        )

    return csv_files


def _accumulate_train_stats_chunked(
    train_stats: dict[str, Any],
    df: pd.DataFrame,
    feature_cols: list[str],
) -> None:
    """Acumula estadísticas de normalización por chunks para limitar el pico de RAM en float64."""
    if len(df) == 0:
        return

    values = df[feature_cols].to_numpy()
    for start in range(0, len(values), STATS_CHUNK):
        chunk = values[start : start + STATS_CHUNK].astype(np.float64)
        accumulate_train_stats(train_stats, chunk)


def _write_split_table(
    writers: dict[str, pq.ParquetWriter],
    schema_cache: dict[str, pa.Schema],
    output_root: Path,
    split_name: str,
    df: pd.DataFrame,
) -> None:
    """Añade una porción ya normalizada al parquet del split."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    if split_name not in writers:
        schema_cache[split_name] = table.schema
        writers[split_name] = pq.ParquetWriter(
            output_root / f"{split_name}.parquet",
            table.schema,
            compression="snappy",
        )
    writers[split_name].write_table(table)


def _validate_and_attach_flow_id(df: pd.DataFrame, day_name: str) -> pd.DataFrame:
    """Adjunta la columna canónica ``flow_id`` al DataFrame de un día."""
    if "id" not in df.columns:
        raise KeyError("Se requiere la columna 'id' para componer el flow_id persistente")

    raw_ids = df["id"].to_numpy()
    if raw_ids.ndim != 1:
        raise ValueError(f"La columna 'id' debe ser 1D, recibido shape {raw_ids.shape}")
    if raw_ids.dtype.kind not in {"i", "u"}:
        raise ValueError("La columna 'id' debe ser entera y no negativa")

    flow_ids = compose_flow_id(raw_ids, day_name)
    if np.unique(flow_ids).size != flow_ids.size:
        raise ValueError(f"'id' no es único en {day_name}; no se puede construir flow_id")

    df = df.copy()
    df["flow_id"] = flow_ids
    return df


def _update_flow_id_hasher(hasher: "hashlib._Hash", flow_ids: pd.Series | np.ndarray) -> None:
    """Actualiza un hash con un chunk de flow_ids."""
    flow_id_array = np.asarray(flow_ids, dtype=np.int64)
    if flow_id_array.ndim != 1:
        raise ValueError(f"flow_ids debe ser 1D, recibido shape {flow_id_array.shape}")
    hasher.update(flow_id_array.tobytes())


def _validate_split_flow_ids(output_root: Path) -> None:
    """Falla si un split publicado repite algún flow_id persistente."""
    for split_name in _PUBLIC_SPLITS:
        split_path = output_root / f"{split_name}.parquet"
        flow_ids = pd.read_parquet(split_path, columns=["flow_id"])["flow_id"].to_numpy(dtype=np.int64)
        if np.unique(flow_ids).size != flow_ids.size:
            raise ValueError(f"{split_name}.parquet tiene valores de flow_id duplicados")


def _ensure_split_files(
    output_root: Path,
    schema_cache: dict[str, pa.Schema],
    reference_columns: list[str],
) -> None:
    """Garantiza que train/val/test.parquet existan incluso si el split está vacío."""
    for split_name in _PUBLIC_SPLITS:
        parquet_path = output_root / f"{split_name}.parquet"
        if parquet_path.exists():
            continue

        if schema_cache:
            schema = next(iter(schema_cache.values()))
            empty_table = pa.table(
                {field.name: pa.array([], type=field.type) for field in schema},
            )
            pq.write_table(empty_table, parquet_path, compression="snappy")
            continue

        empty_df = pd.DataFrame(columns=reference_columns)
        empty_df.to_parquet(parquet_path, compression="snappy", index=False)


def _cleanup_legacy_processed_outputs(output_dir: Path) -> None:
    """Limpia salidas legacy solo cuando el nuevo layout plano está listo."""
    paths_to_remove = [
        output_dir / "by_day",
        output_dir / "e1",
        output_dir / "e2",
        output_dir / "e3",
        output_dir / "metadata_clean.json",
        output_dir / "_tensor_cache.json",
        output_dir / "train.parquet",
        output_dir / "val.parquet",
        output_dir / "test.parquet",
        output_dir / "metadata.json",
        output_dir / "train_features.pt",
        output_dir / "train_labels.pt",
        output_dir / "val_features.pt",
        output_dir / "val_labels.pt",
        output_dir / "test_features.pt",
        output_dir / "test_labels.pt",
        output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["table"],
        output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_json"],
        output_dir / OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS["summary_md"],
    ]

    for path in paths_to_remove:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _promote_flat_outputs(temp_root: Path, output_dir: Path) -> None:
    """Promociona las salidas planas recién generadas al root procesado."""
    _cleanup_legacy_processed_outputs(output_dir)
    for name in _FLAT_LAYOUT_FILES:
        (temp_root / name).replace(output_dir / name)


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


def prepare_data(
    data_raw: Path | None = None,
    output_dir: Path | None = None,
    publish_evidence_dir: Path | None = None,
) -> Path:
    """Construye el layout plano oficial procesado a partir de los CSVs raw."""
    data_raw = data_raw or PATHS["DATA_RAW"]
    output_dir = output_dir or PATHS["DATA_PROCESSED"]
    publish_evidence_dir = (
        Path(publish_evidence_dir) if publish_evidence_dir is not None else None
    )
    data_raw = Path(data_raw)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        dir=output_dir,
        prefix=".prepare_data_",
    ) as temp_dir_str:
        temp_root = Path(temp_dir_str)
        cleaned_days_dir = temp_root / "cleaned_days"
        cleaned_days_dir.mkdir(parents=True, exist_ok=True)

        csv_files = _discover_csv_files(data_raw)
        feature_cols = list(FEATURE_COLS)
        n_features = len(feature_cols)

        # ── Pasada 1: limpieza, target oficial y cleaned_days ───────────
        t0 = perf_counter()
        logger.info("Pass 1/3: Limpiar, codificar y preparar cleaned_days")
        reference_cols: pd.Index | None = None
        rows_before_total = 0
        rows_after_total = 0

        for index, csv_path in enumerate(csv_files, 1):
            t_file = perf_counter()
            day_name = csv_path.stem
            logger.info("  [%d/%d] Procesando %s", index, len(csv_files), csv_path.name)

            df = load_single_csv(csv_path)
            if reference_cols is None:
                reference_cols = df.columns
            elif not df.columns.equals(reference_cols):
                extras = set(df.columns) - set(reference_cols)
                missing = set(reference_cols) - set(df.columns)
                raise ValueError(
                    f"Columnas no coinciden en {csv_path.name}: "
                    f"extras={extras}, faltantes={missing}"
                )

            df["day"] = day_name
            rows_before = len(df)
            df = remove_inf_and_nan_rows(df, feature_cols)
            rows_after = len(df)
            df = encode_attack_groups(df, LABEL_COL, label_to_group=LABEL_TO_GROUP)
            df = _validate_and_attach_flow_id(df, day_name)
            df = attach_graph_window_start(df, timestamp_col="Timestamp")

            df.to_parquet(cleaned_days_dir / f"{day_name}.parquet", compression="snappy", index=False)
            rows_before_total += rows_before
            rows_after_total += rows_after
            logger.info(
                "  [%d/%d] %s: %d→%d filas (%.1fs)",
                index,
                len(csv_files),
                day_name,
                rows_before,
                rows_after,
                perf_counter() - t_file,
            )
            del df
            gc.collect()
        logger.info(
            "Pass 1 completado: %d→%d filas totales, cleaned_days listos (%.1fs)",
            rows_before_total,
            rows_after_total,
            perf_counter() - t0,
        )

        # ── Pasada 2: feature selection y stats de normalización solo en train
        t0 = perf_counter()
        logger.info("Pass 2/3: Ajustar feature selection y normalización sólo con train")
        feature_stats = init_feature_stats(n_features)
        train_stats = init_train_stats(n_features)
        train_flow_count = 0
        train_flow_id_hasher = hashlib.sha256()

        for day_name in ALL_DAYS:
            day_path = cleaned_days_dir / f"{day_name}.parquet"
            if not day_path.exists():
                raise FileNotFoundError(f"{day_path} no existe")

            day_df = pd.read_parquet(day_path)
            day_df = day_df.sort_values("Timestamp", ignore_index=True)

            train_portion = split_e1_day(
                day_df=day_df,
                day_name=day_name,
                day_split=E1_DAY_SPLIT,
                intra_day=E1_INTRA_DAY,
            ).get("train")
            if train_portion is not None and len(train_portion) > 0:
                feature_values = train_portion[feature_cols].to_numpy(dtype=np.float64)
                accumulate_feature_stats(feature_stats, feature_values)
                _accumulate_train_stats_chunked(train_stats, train_portion, feature_cols)
                train_flow_count += len(train_portion)
                _update_flow_id_hasher(train_flow_id_hasher, train_portion["flow_id"])

            del day_df
            gc.collect()

        surviving_cols, constant_dropped, correlated_pairs = compute_feature_selection(
            feature_stats,
            feature_cols,
            threshold=CORRELATION_THRESHOLD,
        )

        log1p_cols, means_dict, stds_dict = compute_norm_params(
            train_stats,
            surviving_cols,
            feature_cols,
            SKEW_THRESHOLD,
        )
        scaler_params = {
            "log1p_cols": log1p_cols,
            "mean": means_dict,
            "std": stds_dict,
        }
        logger.info(
            "Pass 2 completado: train=%d filas, %d→%d features (%.1fs)",
            train_flow_count,
            n_features,
            len(surviving_cols),
            perf_counter() - t0,
        )

        # ── Pasada 3: normalizar y escribir el layout plano ──────────────
        t0 = perf_counter()
        logger.info("Pass 3/3: Normalizar y escribir layout plano")
        writers: dict[str, pq.ParquetWriter] = {}
        schema_cache: dict[str, pa.Schema] = {}
        split_rows = {split_name: 0 for split_name in _PUBLIC_SPLITS}
        split_label_counts = {split_name: [0] * len(ATTACK_GROUP_NAMES) for split_name in _PUBLIC_SPLITS}
        split_days = {split_name: set() for split_name in _PUBLIC_SPLITS}
        reference_columns: list[str] | None = None

        for day_name in ALL_DAYS:
            day_df = pd.read_parquet(cleaned_days_dir / f"{day_name}.parquet")
            day_portions = split_e1_day(
                day_df=day_df,
                day_name=day_name,
                day_split=E1_DAY_SPLIT,
                intra_day=E1_INTRA_DAY,
            )

            for split_name, portion_df in day_portions.items():
                if len(portion_df) == 0:
                    continue

                keep_cols = [
                    col for col in portion_df.columns
                    if col in surviving_cols or col not in FEATURE_COLS
                ]
                portion_df = portion_df[keep_cols]
                normalized = apply_normalization(
                    portion_df,
                    surviving_cols,
                    log1p_cols,
                    means_dict,
                    stds_dict,
                )
                if reference_columns is None:
                    reference_columns = list(normalized.columns)
                _write_split_table(
                    writers=writers,
                    schema_cache=schema_cache,
                    output_root=temp_root,
                    split_name=split_name,
                    df=normalized,
                )
                split_rows[split_name] += len(normalized)
                split_days[split_name].add(day_name)
                if "label_group" in normalized.columns:
                    counts = np.bincount(
                        normalized["label_group"].to_numpy(dtype=np.int64),
                        minlength=len(ATTACK_GROUP_NAMES),
                    )
                    for class_index, value in enumerate(counts.tolist()):
                        split_label_counts[split_name][class_index] += int(value)

            del day_df, day_portions
            gc.collect()

        for writer in writers.values():
            writer.close()

        if reference_columns is None:
            raise ValueError("No se pudo determinar el schema de salida")
        _ensure_split_files(temp_root, schema_cache, reference_columns)
        _validate_split_flow_ids(temp_root)

        split_support = {
            split_name: summarize_split_support(
                split_label_counts[split_name],
                num_rows=split_rows[split_name],
                days=sorted(split_days[split_name]),
            )
            for split_name in _PUBLIC_SPLITS
        }
        for split_name in _PUBLIC_SPLITS:
            _log_split_support(split_name, split_support[split_name])
        if not split_support["val"]["coverage_complete"]:
            logger.warning(
                "Validación incompleta tras el holdout coverage-aware: "
                "ausentes=%s ceiling_fixed7=%.4f",
                split_support["val"]["missing_classes"],
                split_support["val"]["ceiling_fixed7"],
            )

        metadata = {
            "benchmark_id": BENCHMARK_ID,
            "benchmark_seeds": BENCHMARK_SEEDS,
            "dataset_id": DATASET_ID,
            "dataset_version": DATASET_VERSION,
            "eval_strategy": BENCHMARK_SPLIT,
            "output_layout": "flat",
            "fit_split": "train",
            "feature_cols": surviving_cols,
            "scaler_params": scaler_params,
            "clean_report": {
                "rows_before": rows_before_total,
                "rows_after": rows_after_total,
                "rows_dropped": rows_before_total - rows_after_total,
                "features_before": n_features,
                "features_after": len(surviving_cols),
                "features_removed_constant": constant_dropped,
                "features_removed_correlated": [
                    {"kept": kept, "dropped": dropped, "r": corr}
                    for kept, dropped, corr in correlated_pairs
                ],
            },
            "all_days": ALL_DAYS,
            "attack_group_mapping": {str(key): value for key, value in ATTACK_GROUP_NAMES.items()},
            "label_to_group": LABEL_TO_GROUP,
            "rows_total": sum(split_rows.values()),
            "rows_train": split_rows["train"],
            "rows_val": split_rows["val"],
            "rows_test": split_rows["test"],
            "split_support": split_support,
            "split_composition_artifacts": dict(OFFICIAL_SPLIT_COMPOSITION_ARTIFACTS),
            "train_flow_count": train_flow_count,
            "train_flow_id_fingerprint": train_flow_id_hasher.hexdigest(),
            "flow_id_column": "flow_id",
            "flow_id_scheme": "day_ordinal<<56 | raw_id",
            "validation_policy": {
                "name": "canonical_graph_window_holdout",
                "description": (
                    "La validación se asigna con ventanas canónicas de 30 s compartidas "
                    "entre las pipelines tabular y de grafos."
                ),
                "window_column": GRAPH_WINDOW_COLUMN,
                "window_anchor_policy": GRAPH_WINDOW_ANCHOR_POLICY,
                "window_seconds": WINDOW_SIZE_SECONDS,
                "val_ratio": E1_VAL_RATIO,
                "temporal_invariant": "whole_canonical_window",
            },
            "processing_date": date.today().isoformat(),
        }

        with open(temp_root / "metadata.json", "w") as file_obj:
            json.dump(metadata, file_obj, indent=2)
        write_split_composition_artifacts(
            temp_root,
            benchmark_id=metadata["benchmark_id"],
            dataset_id=metadata["dataset_id"],
            dataset_version=metadata["dataset_version"],
            eval_strategy=metadata["eval_strategy"],
            validation_policy=metadata["validation_policy"],
            attack_group_mapping=metadata["attack_group_mapping"],
            split_support=metadata["split_support"],
        )
        validate_split_composition_artifacts_against_processed_splits(
            temp_root,
            expected_split_support=split_support,
        )

        for split_name in _PUBLIC_SPLITS:
            pd.read_parquet(temp_root / f"{split_name}.parquet")
        _promote_flat_outputs(temp_root, output_dir)
        validated_output = validate_split_composition_artifacts_against_processed_splits(
            output_dir,
            expected_split_support=split_support,
        )
        if publish_evidence_dir is not None:
            publish_versioned_split_evidence(
                publish_evidence_dir,
                summary=validated_output["summary"],
            )

        logger.info(
            "Pass 3 completado: train=%d, val=%d, test=%d (%.1fs)",
            split_rows["train"],
            split_rows["val"],
            split_rows["test"],
            perf_counter() - t0,
        )

    return output_dir


def _build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI del entrypoint oficial de preparación de datos."""
    parser = argparse.ArgumentParser(
        description="Prepara el layout tabular plano oficial del benchmark",
    )
    parser.add_argument(
        "--data-raw",
        type=Path,
        default=PATHS["DATA_RAW"],
        help=f"Directorio con los CSVs raw (default: {PATHS['DATA_RAW']}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PATHS["DATA_PROCESSED"],
        help=f"Directorio de salida del layout plano (default: {PATHS['DATA_PROCESSED']}).",
    )
    parser.add_argument(
        "--publish-evidence-dir",
        type=Path,
        default=DEFAULT_PUBLISHED_EVIDENCE_DIR,
        help=(
            "Directorio tracked para publicar la evidencia versionada de composición "
            f"(default: {DEFAULT_PUBLISHED_EVIDENCE_DIR})."
        ),
    )
    return parser


def main() -> None:
    """Ejecuta la pipeline oficial de preparación tabular."""
    args = _build_arg_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.info("=== FC.9: Preparación tabular oficial ===")
    logger.info("Seed: %d", SEED)
    set_seed(SEED)

    t_total = perf_counter()
    output_dir = prepare_data(
        data_raw=args.data_raw,
        output_dir=args.output_dir,
        publish_evidence_dir=args.publish_evidence_dir,
    )
    logger.info("Output: %s", output_dir)
    logger.info("=== FC.9 completado en %.1fs ===", perf_counter() - t_total)


if __name__ == "__main__":
    main()
