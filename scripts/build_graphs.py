""" Construye el layout oficial de grafos a partir del layout tabular plano.

Lee `data/processed/{train,val,test}.parquet` día a día para limitar RAM.
Genera `data/graphs/{train,val,test}/graph_XXXXX.pt` y reemplaza el root
completo de salida al final para evitar mezclar grafos antiguos con nuevos.
"""

import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
from datetime import date
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALL_DAYS,
    BENCHMARK_ID,
    BENCHMARK_SPLIT,
    DATASET_ID,
    DATASET_VERSION,
    GRAPH_WINDOW_COLUMN,
    GATV2_SELF_LOOP_EDGE_ATTR,
    GRAPH_EDGE_ATTR_NAMES,
    GRAPH_EDGE_ATTR_STORAGE_DTYPE,
    GRAPH_EDGE_SEMANTICS,
    HOST_FEATURE_NAMES,
    NUM_CLASSES,
    PATHS,
    SEED,
    WINDOW,
)
from src.data.graph_builder import (
    BipartiteGraphBuilder,
    build_host_feature_matrix,
    group_canonical_windows,
    save_graph_metadata,
)
from src.data.graph_audit import (
    GRAPH_AUDIT_COLUMNS,
    GRAPH_AUDIT_FILENAME,
    GRAPH_AUDIT_SUMMARY_JSON_FILENAME,
    GRAPH_AUDIT_SUMMARY_MD_FILENAME,
    build_graph_audit_report,
    compute_graph_audit_row,
    publish_versioned_graph_audit_evidence,
    render_graph_audit_markdown,
    summarize_graph_audit_frame,
    validate_graph_audit_artifacts_against_graph_root,
)
from src.data.preprocessing import (
    accumulate_train_stats,
    compute_norm_params,
    init_train_stats,
)
from src.utils.split_composition import (
    compare_split_support_records,
    validate_split_composition_artifacts_against_processed_splits,
)
from src.utils.split_contract import summarize_split_support
from src.utils.reproducibility import set_seed

if TYPE_CHECKING:
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)

__all__ = ["process_split", "build_graphs", "main"]

DEFAULT_PUBLISHED_EVIDENCE_DIR: Path = PROJECT_ROOT / "docs" / "official_evidence"


def _log_split_support(split_name: str, split_support: dict[str, object]) -> None:
    """Resumen compacto del soporte del split para el metadata de grafos."""
    logger.info(
        "Soporte split de grafos %s: filas=%d days=%s presentes=%s ausentes=%s "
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


def _require_graph_window_start(
    df: pd.DataFrame,
    *,
    split_name: str,
    day_name: str,
) -> None:
    """Falla rápido si el layout procesado no tiene ventana canónica."""
    if GRAPH_WINDOW_COLUMN not in df.columns:
        raise ValueError(
            f"El split procesado '{split_name}' día '{day_name}' no tiene "
            f"la columna requerida '{GRAPH_WINDOW_COLUMN}'"
        )


def _save_single_graph(
    data: "Data",
    output_dir: Path,
    index: int,
    prefix: str = "graph",
) -> None:
    """Guarda un único ``Data`` de PyG convirtiendo ``pd.Timestamp`` a float32."""
    clone = data.clone()
    for attr in ("timestamp_start", "timestamp_end"):
        val = getattr(clone, attr, None)
        if val is not None and isinstance(val, pd.Timestamp):
            setattr(clone, attr, torch.tensor(val.timestamp(), dtype=torch.float32))
    torch.save(clone, output_dir / f"{prefix}_{index:05d}.pt")


def _replace_directory_atomically(source_dir: Path, dest_dir: Path) -> None:
    """Reemplaza ``dest_dir`` por ``source_dir`` eliminando lo previo de forma atómica."""
    source_dir = Path(source_dir)
    dest_dir = Path(dest_dir)
    backup_dir = dest_dir.with_name(f".{dest_dir.name}_old_{uuid4().hex}")
    had_backup = False

    if dest_dir.exists():
        dest_dir.rename(backup_dir)
        had_backup = True

    try:
        source_dir.rename(dest_dir)
    except Exception:
        if had_backup and backup_dir.exists():
            backup_dir.rename(dest_dir)
        raise

    if backup_dir.exists():
        shutil.rmtree(backup_dir)


def _slice_scaler_params(
    scaler_params: dict[str, object] | None,
    feature_names: list[str],
) -> dict[str, object] | None:
    """Restringe el payload del scaler a un subconjunto de columnas."""
    if scaler_params is None:
        return None

    log1p_cols = scaler_params.get("log1p_cols", [])
    means = scaler_params.get("mean", {})
    stds = scaler_params.get("std", {})
    if not isinstance(log1p_cols, list):
        raise ValueError("scaler_params['log1p_cols'] debe ser una lista")
    if not isinstance(means, dict):
        raise ValueError("scaler_params['mean'] debe ser un dict")
    if not isinstance(stds, dict):
        raise ValueError("scaler_params['std'] debe ser un dict")

    return {
        "log1p_cols": [name for name in log1p_cols if name in feature_names],
        "mean": {name: means[name] for name in feature_names if name in means},
        "std": {name: stds[name] for name in feature_names if name in stds},
    }


def _fit_host_feature_scaler(
    parquet_path: Path,
    builder: BipartiteGraphBuilder,
    scaler_params: dict[str, object] | None,
) -> dict[str, object]:
    """Ajusta la normalización de features de host con train únicamente."""
    logger.info("Ajustando scaler de features de host desde %s", parquet_path)
    train_stats = init_train_stats(len(HOST_FEATURE_NAMES))

    days_in_split = (
        pd.read_parquet(parquet_path, columns=["day"])["day"]
        .unique()
        .tolist()
    )
    day_order = {day: idx for idx, day in enumerate(ALL_DAYS)}
    days_in_split = sorted(days_in_split, key=lambda day: day_order.get(day, 999))

    for day in days_in_split:
        day_df = pd.read_parquet(parquet_path, filters=[("day", "==", day)])
        if len(day_df) == 0:
            del day_df
            continue

        _require_graph_window_start(day_df, split_name="train", day_name=day)

        windows = group_canonical_windows(
            day_df,
            window_col=GRAPH_WINDOW_COLUMN,
            min_flows=builder.min_flows,
            max_flows=builder.max_flows,
        )
        for window_df in windows:
            host_features, _ = build_host_feature_matrix(
                window_df,
                scaler_params=scaler_params,
            )
            if host_features.numel() == 0:
                continue
            accumulate_train_stats(train_stats, host_features.numpy())

        del day_df, windows
        gc.collect()

    log1p_cols, means_dict, stds_dict = compute_norm_params(
        train_stats,
        HOST_FEATURE_NAMES,
        HOST_FEATURE_NAMES,
    )
    scaler = {
        "log1p_cols": log1p_cols,
        "mean": means_dict,
        "std": stds_dict,
    }
    logger.info("Scaler de features de host ajustado: %d columnas log1p", len(log1p_cols))
    return scaler


def _collect_day_flow_audit(
    graphs: list["Data"],
    split_name: str,
    day_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Recoge flow ids/labels de un día y falla si hay duplicados."""
    if not graphs:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    day_flow_ids = torch.cat([graph.flow_id[graph.flow_mask] for graph in graphs]).cpu().numpy()
    day_flow_labels = torch.cat([graph.y[graph.flow_mask] for graph in graphs]).cpu().numpy()
    if np.unique(day_flow_ids).size != day_flow_ids.size:
        raise ValueError(
            f"Detectados flow_id duplicados en split={split_name}, day={day_name}. "
            "Los grafos oficiales deben ser disjuntos."
        )
    return day_flow_ids.astype(np.int64, copy=False), day_flow_labels.astype(np.int64, copy=False)


def process_split(
    split_name: str,
    parquet_path: Path,
    output_dir: Path,
    feature_cols: list[str],
    builder: BipartiteGraphBuilder,
    scaler_params: dict[str, object] | None = None,
    host_scaler_params: dict[str, object] | None = None,
    official_split_support: dict[str, object] | None = None,
) -> tuple[int, pd.DataFrame, dict[str, object]]:
    """Procesa un split día a día y persiste su auditoría estructural."""
    t_split = perf_counter()
    logger.info("=== Split: %s ===", split_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_dir = output_dir / split_name
    tmp_split_dir = output_dir / f".{split_name}_tmp_{uuid4().hex}"
    tmp_split_dir.mkdir(parents=True, exist_ok=False)

    try:
        days_in_split = (
            pd.read_parquet(parquet_path, columns=["day"])["day"]
            .unique()
            .tolist()
        )

        day_order = {day: idx for idx, day in enumerate(ALL_DAYS)}
        days_in_split = sorted(days_in_split, key=lambda day: day_order.get(day, 999))
        logger.info("  Días en %s: %s", split_name, days_in_split)

        offset = 0
        total_flows = 0
        serialized_flow_nodes = 0
        label_counts = [0] * NUM_CLASSES
        unique_label_counts = [0] * NUM_CLASSES
        flow_id_hasher = hashlib.sha256()
        flow_id_set_hasher = hashlib.sha256()
        audit_rows: list[dict[str, object]] = []

        for day_idx, day in enumerate(days_in_split, 1):
            t_day = perf_counter()
            logger.info("  [%d/%d] Procesando día %s", day_idx, len(days_in_split), day)

            day_df = pd.read_parquet(parquet_path, filters=[("day", "==", day)])
            n_rows = len(day_df)
            total_flows += n_rows

            if n_rows == 0:
                logger.warning("  Día %s sin filas, skip", day)
                del day_df
                continue

            _require_graph_window_start(day_df, split_name=split_name, day_name=day)

            graphs = builder.build_from_dataframe(
                day_df,
                feature_cols,
                scaler_params=scaler_params,
                host_scaler_params=host_scaler_params,
            )
            n_graphs = len(graphs)
            day_flow_ids, day_flow_labels = _collect_day_flow_audit(graphs, split_name, day)
            serialized_flow_nodes += int(day_flow_ids.size)
            flow_id_hasher.update(day_flow_ids.tobytes())
            # flow_id codifica el ordinal de día, así que los únicos por día
            # ordenados y hasheados cronológicamente dan un fingerprint del split
            # independiente del orden interno.
            flow_id_set_hasher.update(np.unique(day_flow_ids).tobytes())
            if day_flow_labels.size > 0:
                day_counts = np.bincount(day_flow_labels, minlength=NUM_CLASSES)
                for class_idx in range(NUM_CLASSES):
                    label_counts[class_idx] += int(day_counts[class_idx])
                    unique_label_counts[class_idx] += int(day_counts[class_idx])

            for i, graph in enumerate(graphs):
                graph_index = offset + i
                graph_file = f"graph_{graph_index:05d}.pt"
                _save_single_graph(graph, tmp_split_dir, graph_index)
                audit_rows.append(
                    compute_graph_audit_row(
                        graph,
                        split_name=split_name,
                        graph_index=graph_index,
                        graph_file=graph_file,
                        day=day,
                    )
                )

            logger.info(
                "  [%d/%d] %s: %d filas → %d grafos, %d flow nodes auditados (%.1fs)",
                day_idx,
                len(days_in_split),
                day,
                n_rows,
                n_graphs,
                day_flow_ids.size,
                perf_counter() - t_day,
            )

            offset += n_graphs
            del day_df, graphs
            gc.collect()

        effective_host_feature_names = HOST_FEATURE_NAMES[: min(
            len(HOST_FEATURE_NAMES),
            len(feature_cols),
        )]
        audit_frame = pd.DataFrame.from_records(
            audit_rows,
            columns=GRAPH_AUDIT_COLUMNS,
        )
        audit_sidecar_path = tmp_split_dir / GRAPH_AUDIT_FILENAME
        audit_frame.to_parquet(audit_sidecar_path, index=False)
        audit_summary = summarize_graph_audit_frame(
            audit_frame,
            split_name=split_name,
            sidecar_file=GRAPH_AUDIT_FILENAME,
        )
        split_support = summarize_split_support(
            label_counts,
            num_rows=serialized_flow_nodes,
            days=days_in_split,
        )
        if official_split_support is not None:
            compare_split_support_records(
                split_name,
                official_split_support,
                split_support,
                context=f"serialización de grafos en {split_dir} vs composición del split procesado",
            )
        save_graph_metadata(
            output_dir=tmp_split_dir,
            window_seconds=builder.window_seconds,
            stride_seconds=builder.stride_seconds,
            min_flows=builder.min_flows,
            max_flows=builder.max_flows,
            feature_cols=feature_cols,
            num_graphs=offset,
            extra={
                "split": split_name,
                "benchmark_id": BENCHMARK_ID,
                "benchmark_split": BENCHMARK_SPLIT,
                "dataset_id": DATASET_ID,
                "dataset_version": DATASET_VERSION,
                "days": days_in_split,
                "total_flows": total_flows,
                "serialized_flow_nodes": serialized_flow_nodes,
                "unique_flow_ids": serialized_flow_nodes,
                "retained_flow_ids": serialized_flow_nodes,
                "flow_id_fingerprint": flow_id_hasher.hexdigest(),
                "flow_id_set_fingerprint": flow_id_set_hasher.hexdigest(),
                "flow_id_column": "flow_id",
                "window_column": GRAPH_WINDOW_COLUMN,
                "label_counts": label_counts,
                "unique_label_counts": unique_label_counts,
                **split_support,
                "duplicate_flow_ids_detected": False,
                "num_host_features": len(effective_host_feature_names),
                "host_feature_names": effective_host_feature_names,
                "edge_attr_dim": len(GRAPH_EDGE_ATTR_NAMES),
                "edge_attr_names": GRAPH_EDGE_ATTR_NAMES,
                "edge_semantics": GRAPH_EDGE_SEMANTICS,
                "edge_attr_storage_dtype": GRAPH_EDGE_ATTR_STORAGE_DTYPE,
                "precomputed_self_loops": True,
                "gatv2_self_loop_edge_attr": GATV2_SELF_LOOP_EDGE_ATTR,
                "structure_audit_sidecar": GRAPH_AUDIT_FILENAME,
                "structure_audit_summary": audit_summary,
                "host_scaler_params": _slice_scaler_params(
                    host_scaler_params,
                    effective_host_feature_names,
                ),
            },
            source_parquet=parquet_path,
        )
        _log_split_support(split_name, split_support)

        _replace_directory_atomically(tmp_split_dir, split_dir)
    except Exception:
        if tmp_split_dir.exists():
            shutil.rmtree(tmp_split_dir)
        raise

    logger.info(
        "  %s completado: %d grafos, %d flujos (%.1fs)",
        split_name,
        offset,
        total_flows,
        perf_counter() - t_split,
    )
    logger.info(
        "  Auditoría estructural %s: triviales=%d/%d, low_context=%d/%d, avg_peer_flows=%.2f",
        split_name,
        audit_summary["trivial_graphs"]["count"],
        audit_summary["graph_count"],
        audit_summary["low_context_graphs"]["count"],
        audit_summary["graph_count"],
        audit_summary["flow_weighted_context"]["avg_peer_flows"],
    )
    return offset, audit_frame, audit_summary


def _load_processed_metadata(processed_dir: Path) -> dict[str, object]:
    """Carga el metadata.json del root procesado."""
    meta_path = processed_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{meta_path} no encontrado. Genera antes data/processed/metadata.json."
        )

    with open(meta_path) as f:
        metadata = json.load(f)

    feature_cols = metadata.get("feature_cols")
    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError("metadata.json debe contener feature_cols no vacío")

    return metadata


def build_graphs(
    processed_dir: Path,
    graphs_dir: Path,
    builder: BipartiteGraphBuilder,
    publish_evidence_dir: Path | None = None,
) -> None:
    """Construye y publica el root completo de grafos desde el layout procesado."""
    metadata = _load_processed_metadata(processed_dir)
    split_composition_summary = validate_split_composition_artifacts_against_processed_splits(
        processed_dir
    )["summary"]
    feature_cols = metadata["feature_cols"]
    scaler_params = metadata.get("scaler_params")
    train_parquet = processed_dir / "train.parquet"
    host_scaler_params = _fit_host_feature_scaler(
        train_parquet,
        builder,
        scaler_params,
    )

    logger.info("Features: %d columnas", len(feature_cols))

    temp_graphs_root = graphs_dir.parent / f".{graphs_dir.name}_tmp_{uuid4().hex}"
    temp_graphs_root.mkdir(parents=True, exist_ok=False)
    split_audits: dict[str, pd.DataFrame] = {}

    try:
        for split in ("train", "val", "test"):
            parquet_path = processed_dir / f"{split}.parquet"
            if not parquet_path.exists():
                raise FileNotFoundError(f"{parquet_path} no encontrado")
            _, audit_frame, _ = process_split(
                split_name=split,
                parquet_path=parquet_path,
                output_dir=temp_graphs_root,
                feature_cols=feature_cols,
                builder=builder,
                scaler_params=scaler_params,
                host_scaler_params=host_scaler_params,
                official_split_support=split_composition_summary["splits"][split],
            )
            split_audits[split] = audit_frame

        audit_context = {
            "benchmark_id": BENCHMARK_ID,
            "benchmark_split": BENCHMARK_SPLIT,
            "dataset_id": DATASET_ID,
            "dataset_version": DATASET_VERSION,
            "window_seconds": builder.window_seconds,
            "stride_seconds": builder.stride_seconds,
            "min_flows": builder.min_flows,
            "max_flows": builder.max_flows,
        }
        audit_report = build_graph_audit_report(
            split_audits,
            context=audit_context,
        )
        with open(temp_graphs_root / GRAPH_AUDIT_SUMMARY_JSON_FILENAME, "w") as file_obj:
            json.dump(audit_report, file_obj, indent=2)
        (temp_graphs_root / GRAPH_AUDIT_SUMMARY_MD_FILENAME).write_text(
            render_graph_audit_markdown(audit_report)
        )
        validated_temp_root = validate_graph_audit_artifacts_against_graph_root(
            temp_graphs_root,
            expected_context=audit_context,
        )

        _replace_directory_atomically(temp_graphs_root, graphs_dir)
        if publish_evidence_dir is not None:
            publish_versioned_graph_audit_evidence(
                publish_evidence_dir,
                summary=validated_temp_root["summary"],
                markdown=validated_temp_root["markdown"],
            )
    except Exception:
        if temp_graphs_root.exists():
            shutil.rmtree(temp_graphs_root)
        raise


def _build_arg_parser() -> argparse.ArgumentParser:
    """Parser CLI del entrypoint oficial de construcción de grafos."""
    parser = argparse.ArgumentParser(
        description="Construcción de grafos bipartitos desde splits tabulares planos",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PATHS["DATA_PROCESSED"],
        help=f"Directorio del layout tabular plano (default: {PATHS['DATA_PROCESSED']}).",
    )
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=PATHS["DATA_GRAPHS"],
        help=f"Directorio de salida de grafos (default: {PATHS['DATA_GRAPHS']}).",
    )
    parser.add_argument(
        "--publish-evidence-dir",
        type=Path,
        default=DEFAULT_PUBLISHED_EVIDENCE_DIR,
        help=(
            "Directorio tracked para publicar la evidencia versionada de auditoría "
            f"estructural (default: {DEFAULT_PUBLISHED_EVIDENCE_DIR})."
        ),
    )
    return parser


def main() -> None:
    """Ejecuta el pipeline oficial de construcción de grafos."""
    args = _build_arg_parser().parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    t_total = perf_counter()
    logger.info("=== FC.10: Construcción de grafos bipartitos ===")
    logger.info("Seed: %d", SEED)
    set_seed(SEED)

    processed_dir = args.processed_dir
    graphs_dir = args.graphs_dir

    logger.info(
        "Parámetros: window=%ds, stride=%ds, min_flows=%d, max_flows=%s",
        WINDOW["size_seconds"],
        WINDOW["stride_seconds"],
        WINDOW["min_flows"],
        WINDOW.get("max_flows", "None"),
    )

    builder = BipartiteGraphBuilder(
        window_seconds=WINDOW["size_seconds"],
        stride_seconds=WINDOW["stride_seconds"],
        min_flows=WINDOW["min_flows"],
        max_flows=WINDOW.get("max_flows"),
    )

    build_graphs(
        processed_dir=processed_dir,
        graphs_dir=graphs_dir,
        builder=builder,
        publish_evidence_dir=args.publish_evidence_dir,
    )

    elapsed_total = perf_counter() - t_total
    logger.info("=== Resumen ===")
    logger.info(
        "  Window: %ds, Stride: %ds, Min flows: %d",
        WINDOW["size_seconds"],
        WINDOW["stride_seconds"],
        WINDOW["min_flows"],
    )
    logger.info("  Tiempo total: %.1fs", elapsed_total)
    logger.info("  Fecha: %s", date.today().isoformat())
    logger.info("=== FC.10 completado ===")


if __name__ == "__main__":
    main()
