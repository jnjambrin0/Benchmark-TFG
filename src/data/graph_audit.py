"""Auditoría estructural oficial de los grafos del benchmark."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.utils.run_artifacts import load_json_file, write_json

GRAPH_AUDIT_FORMAT_VERSION = 1
GRAPH_AUDIT_FILENAME = "structure_audit.parquet"
GRAPH_AUDIT_SUMMARY_JSON_FILENAME = "structure_audit_summary.json"
GRAPH_AUDIT_SUMMARY_MD_FILENAME = "structure_audit_summary.md"
GRAPH_AUDIT_SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
VERSIONED_GRAPH_AUDIT_EVIDENCE_ARTIFACTS: dict[str, str] = {
    "summary_json": GRAPH_AUDIT_SUMMARY_JSON_FILENAME,
    "summary_md": GRAPH_AUDIT_SUMMARY_MD_FILENAME,
}

GRAPH_AUDIT_COLUMNS: tuple[str, ...] = (
    "split",
    "graph_index",
    "graph_file",
    "day",
    "timestamp_start",
    "timestamp_end",
    "num_nodes",
    "num_edges",
    "num_flow_nodes",
    "num_host_nodes",
    "incidence_edges",
    "num_components",
    "largest_component_size",
    "largest_component_flow_nodes",
    "largest_component_node_share",
    "largest_component_flow_share",
    "host_flow_density",
    "avg_flow_degree",
    "avg_host_degree",
    "flow_host_neighbors_mean",
    "flow_host_neighbors_median",
    "flow_host_neighbors_p90",
    "flow_host_neighbors_sum",
    "flow_peer_context_mean",
    "flow_peer_context_median",
    "flow_peer_context_p90",
    "flow_peer_context_max",
    "flow_peer_context_sum",
    "flow_peer_context_zero_count",
    "flow_peer_context_zero_fraction",
    "flow_peer_context_le1_count",
    "flow_peer_context_le1_fraction",
    "flow_peer_context_le5_count",
    "flow_peer_context_le5_fraction",
    "all_flows_zero_peer_context",
    "is_low_context_graph",
    "is_single_flow_graph",
)

_GRAPH_WEIGHTED_QUANTILE_METRICS: tuple[str, ...] = (
    "num_flow_nodes",
    "num_host_nodes",
    "num_nodes",
    "num_edges",
    "incidence_edges",
    "num_components",
    "largest_component_size",
    "largest_component_flow_nodes",
    "largest_component_node_share",
    "largest_component_flow_share",
    "host_flow_density",
    "avg_flow_degree",
    "avg_host_degree",
    "flow_host_neighbors_mean",
    "flow_host_neighbors_median",
    "flow_host_neighbors_p90",
    "flow_peer_context_mean",
    "flow_peer_context_median",
    "flow_peer_context_p90",
    "flow_peer_context_max",
)

__all__ = [
    "GRAPH_AUDIT_COLUMNS",
    "GRAPH_AUDIT_FILENAME",
    "GRAPH_AUDIT_FORMAT_VERSION",
    "GRAPH_AUDIT_SPLIT_NAMES",
    "GRAPH_AUDIT_SUMMARY_JSON_FILENAME",
    "GRAPH_AUDIT_SUMMARY_MD_FILENAME",
    "VERSIONED_GRAPH_AUDIT_EVIDENCE_ARTIFACTS",
    "build_graph_audit_report",
    "compute_graph_audit_row",
    "empty_graph_audit_frame",
    "publish_versioned_graph_audit_evidence",
    "render_graph_audit_markdown",
    "summarize_graph_audit_frame",
    "validate_graph_audit_artifacts_against_graph_root",
]


def _as_python_int(value: Any) -> int:
    """Convierte un valor tipo entero a ``int`` de Python."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"Se esperaba tensor escalar, recibido shape {tuple(value.shape)}")
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"Se esperaba valor entero, recibido {type(value).__name__}")
    return int(value)


def _coerce_timestamp(value: Any) -> pd.Timestamp | None:
    """Normalize graph timestamps for parquet storage."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return value.tz_localize(None) if value.tzinfo is not None else value
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"El tensor de timestamp debe ser escalar, recibido {tuple(value.shape)}")
        return pd.Timestamp(float(value.item()), unit="s")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.Timestamp(float(value), unit="s")
    raise ValueError(f"Tipo de timestamp no soportado: {type(value).__name__}")


def empty_graph_audit_frame() -> pd.DataFrame:
    """Devuelve un DataFrame de audit vacío con el schema canónico."""
    return pd.DataFrame(columns=GRAPH_AUDIT_COLUMNS)


def _load_graph_audit_frame(path: Path) -> pd.DataFrame:
    """Carga un parquet de audit de grafos y exige el schema canónico."""
    if not path.exists():
        raise FileNotFoundError(f"Falta el artefacto oficial del audit de grafos: {path}")

    frame = pd.read_parquet(path)
    missing_columns = [column for column in GRAPH_AUDIT_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            f"Graph audit sidecar {path} is missing required columns: {missing_columns}"
        )
    return frame.loc[:, list(GRAPH_AUDIT_COLUMNS)].copy()


def _extract_host_flow_incidence(data: Any) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Return unique undirected host-flow incidences from one serialized graph."""
    if not hasattr(data, "edge_index") or not hasattr(data, "flow_mask"):
        raise ValueError("El audit de grafos requiere los tensores edge_index y flow_mask")

    flow_mask = np.asarray(data.flow_mask.cpu().numpy(), dtype=bool)
    num_nodes = flow_mask.shape[0]
    if num_nodes == 0:
        raise ValueError("No se puede auditar un grafo vacío")

    num_flows = int(flow_mask.sum())
    num_hosts = num_nodes - num_flows
    if num_flows <= 0 or num_hosts <= 0:
        raise ValueError(
            "Structural audit expects at least one flow node and one host node, "
            f"got num_flows={num_flows}, num_hosts={num_hosts}"
        )

    host_positions = np.full(num_nodes, -1, dtype=np.int64)
    flow_positions = np.full(num_nodes, -1, dtype=np.int64)
    host_positions[~flow_mask] = np.arange(num_hosts, dtype=np.int64)
    flow_positions[flow_mask] = np.arange(num_flows, dtype=np.int64)

    edge_index = np.asarray(data.edge_index.cpu().numpy(), dtype=np.int64)
    rows = edge_index[0]
    cols = edge_index[1]
    non_loop_mask = rows != cols

    host_to_flow_mask = non_loop_mask & (~flow_mask[rows]) & flow_mask[cols]
    flow_to_host_mask = non_loop_mask & flow_mask[rows] & (~flow_mask[cols])

    host_ids = np.concatenate(
        [
            host_positions[rows[host_to_flow_mask]],
            host_positions[cols[flow_to_host_mask]],
        ]
    )
    flow_ids = np.concatenate(
        [
            flow_positions[cols[host_to_flow_mask]],
            flow_positions[rows[flow_to_host_mask]],
        ]
    )

    if host_ids.size == 0:
        raise ValueError("El audit no encontró incidencias host-flow")

    incidence = np.column_stack((host_ids, flow_ids))
    unique_incidence = np.unique(incidence, axis=0)
    return (
        unique_incidence[:, 0].astype(np.int64, copy=False),
        unique_incidence[:, 1].astype(np.int64, copy=False),
        num_hosts,
        num_flows,
    )


def _build_incidence_index(
    host_ids: np.ndarray,
    flow_ids: np.ndarray,
    *,
    num_hosts: int,
    num_flows: int,
) -> dict[str, np.ndarray]:
    """Build CSR-like indexes for host->flows and flow->hosts traversals."""
    host_order = np.lexsort((flow_ids, host_ids))
    host_sorted = host_ids[host_order]
    flows_by_host = flow_ids[host_order]
    host_degree = np.bincount(host_sorted, minlength=num_hosts).astype(np.int64, copy=False)
    host_offsets = np.concatenate(
        ([0], np.cumsum(host_degree, dtype=np.int64)),
        axis=0,
    )

    flow_order = np.lexsort((host_ids, flow_ids))
    flow_sorted = flow_ids[flow_order]
    hosts_by_flow = host_ids[flow_order]
    flow_degree = np.bincount(flow_sorted, minlength=num_flows).astype(np.int64, copy=False)
    flow_offsets = np.concatenate(
        ([0], np.cumsum(flow_degree, dtype=np.int64)),
        axis=0,
    )

    return {
        "host_degree": host_degree,
        "host_offsets": host_offsets,
        "flows_by_host": flows_by_host,
        "flow_degree": flow_degree,
        "flow_offsets": flow_offsets,
        "hosts_by_flow": hosts_by_flow,
    }


def _compute_component_metrics(
    host_ids: np.ndarray,
    flow_ids: np.ndarray,
    *,
    num_hosts: int,
    num_flows: int,
) -> tuple[int, int, int]:
    """Compute component counts over the undirected host-flow incidence graph."""
    total_nodes = num_hosts + num_flows
    rows = np.concatenate([host_ids, num_hosts + flow_ids])
    cols = np.concatenate([num_hosts + flow_ids, host_ids])
    data = np.ones(rows.size, dtype=np.uint8)
    adjacency = coo_matrix((data, (rows, cols)), shape=(total_nodes, total_nodes)).tocsr()
    num_components, labels = connected_components(
        adjacency,
        directed=False,
        return_labels=True,
    )
    component_sizes = np.bincount(labels, minlength=num_components).astype(np.int64, copy=False)
    flow_component_sizes = np.bincount(
        labels[num_hosts:],
        minlength=num_components,
    ).astype(np.int64, copy=False)

    largest_component_index = int(np.argmax(component_sizes))
    return (
        int(num_components),
        int(component_sizes[largest_component_index]),
        int(flow_component_sizes[largest_component_index]),
    )


def _compute_peer_context(
    *,
    host_degree: np.ndarray,
    flow_degree: np.ndarray,
    host_offsets: np.ndarray,
    flows_by_host: np.ndarray,
    flow_offsets: np.ndarray,
    hosts_by_flow: np.ndarray,
) -> np.ndarray:
    """Número exacto de flujos vecinos alcanzables desde cada flow en dos hops."""
    num_flows = int(flow_degree.shape[0])
    peer_context = np.zeros(num_flows, dtype=np.int64)
    if num_flows == 0:
        return peer_context

    max_flow_degree = int(flow_degree.max())
    if max_flow_degree <= 2:
        primary_host = np.full(num_flows, -1, dtype=np.int64)
        secondary_host = np.full(num_flows, -1, dtype=np.int64)
        nonzero_mask = flow_degree > 0
        nonzero_indices = np.flatnonzero(nonzero_mask)
        primary_host[nonzero_indices] = hosts_by_flow[flow_offsets[:-1][nonzero_mask]]

        degree_two_mask = flow_degree == 2
        degree_two_indices = np.flatnonzero(degree_two_mask)
        secondary_host[degree_two_indices] = hosts_by_flow[flow_offsets[:-1][degree_two_mask] + 1]

        degree_one_mask = flow_degree == 1
        degree_one_indices = np.flatnonzero(degree_one_mask)
        if degree_one_indices.size > 0:
            peer_context[degree_one_indices] = host_degree[primary_host[degree_one_indices]] - 1

        if degree_two_indices.size > 0:
            pair_keys = np.empty(degree_two_indices.size, dtype=[("a", np.int64), ("b", np.int64)])
            pair_keys["a"] = np.minimum(
                primary_host[degree_two_indices],
                secondary_host[degree_two_indices],
            )
            pair_keys["b"] = np.maximum(
                primary_host[degree_two_indices],
                secondary_host[degree_two_indices],
            )
            unique_pairs, pair_counts = np.unique(pair_keys, return_counts=True)
            pair_lookup = np.searchsorted(unique_pairs, pair_keys)
            intersection_sizes = pair_counts[pair_lookup]
            peer_context[degree_two_indices] = (
                host_degree[primary_host[degree_two_indices]]
                + host_degree[secondary_host[degree_two_indices]]
                - intersection_sizes
                - 1
            )
        return peer_context

    # Fallback for future graph definitions with higher flow degree.
    for flow_index in range(num_flows):
        host_neighbors = hosts_by_flow[flow_offsets[flow_index]: flow_offsets[flow_index + 1]]
        if host_neighbors.size == 0:
            continue
        peer_candidates = [
            flows_by_host[host_offsets[host_index]: host_offsets[host_index + 1]]
            for host_index in host_neighbors
        ]
        peer_context[flow_index] = int(
            np.unique(np.concatenate(peer_candidates)).size - 1
        )
    return peer_context


def _quantile_summary(series: pd.Series) -> dict[str, float]:
    """Return compact p10/p50/p90 stats for one numeric per-graph metric."""
    values = series.to_numpy(dtype=np.float64, copy=False)
    if values.size == 0:
        return {"p10": 0.0, "p50": 0.0, "p90": 0.0}
    quantiles = np.quantile(values, [0.10, 0.50, 0.90])
    return {
        "p10": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p90": float(quantiles[2]),
    }


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide safely, returning 0.0 for empty denominators."""
    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)


def compute_graph_audit_row(
    data: Any,
    *,
    split_name: str,
    graph_index: int,
    graph_file: str,
    day: str | None = None,
) -> dict[str, object]:
    """Calcula todas las métricas de audit estructural de un grafo."""
    num_nodes = int(data.x.shape[0])
    num_edges = int(data.edge_index.shape[1])
    num_flow_nodes = _as_python_int(getattr(data, "num_flows", int(data.flow_mask.sum().item())))
    num_host_nodes = _as_python_int(getattr(data, "num_hosts", num_nodes - num_flow_nodes))

    host_ids, flow_ids, derived_num_hosts, derived_num_flows = _extract_host_flow_incidence(data)
    if derived_num_hosts != num_host_nodes or derived_num_flows != num_flow_nodes:
        raise ValueError(
            "Graph audit node partition mismatch: "
            f"derived hosts/flows=({derived_num_hosts}, {derived_num_flows}) "
            f"vs graph metadata=({num_host_nodes}, {num_flow_nodes})"
        )

    incidence_edges = int(host_ids.size)
    index = _build_incidence_index(
        host_ids,
        flow_ids,
        num_hosts=num_host_nodes,
        num_flows=num_flow_nodes,
    )
    flow_degree = index["flow_degree"]
    host_degree = index["host_degree"]
    peer_context = _compute_peer_context(
        host_degree=host_degree,
        flow_degree=flow_degree,
        host_offsets=index["host_offsets"],
        flows_by_host=index["flows_by_host"],
        flow_offsets=index["flow_offsets"],
        hosts_by_flow=index["hosts_by_flow"],
    )
    num_components, largest_component_size, largest_component_flow_nodes = _compute_component_metrics(
        host_ids,
        flow_ids,
        num_hosts=num_host_nodes,
        num_flows=num_flow_nodes,
    )

    flow_degree_quantiles = np.quantile(flow_degree.astype(np.float64), [0.50, 0.90])
    peer_context_quantiles = np.quantile(peer_context.astype(np.float64), [0.50, 0.90])
    zero_count = int((peer_context == 0).sum())
    le1_count = int((peer_context <= 1).sum())
    le5_count = int((peer_context <= 5).sum())

    return {
        "split": split_name,
        "graph_index": int(graph_index),
        "graph_file": graph_file,
        "day": day,
        "timestamp_start": _coerce_timestamp(getattr(data, "timestamp_start", None)),
        "timestamp_end": _coerce_timestamp(getattr(data, "timestamp_end", None)),
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "num_flow_nodes": num_flow_nodes,
        "num_host_nodes": num_host_nodes,
        "incidence_edges": incidence_edges,
        "num_components": int(num_components),
        "largest_component_size": int(largest_component_size),
        "largest_component_flow_nodes": int(largest_component_flow_nodes),
        "largest_component_node_share": _safe_divide(largest_component_size, num_nodes),
        "largest_component_flow_share": _safe_divide(largest_component_flow_nodes, num_flow_nodes),
        "host_flow_density": _safe_divide(incidence_edges, num_host_nodes * num_flow_nodes),
        "avg_flow_degree": float(flow_degree.mean()),
        "avg_host_degree": float(host_degree.mean()),
        "flow_host_neighbors_mean": float(flow_degree.mean()),
        "flow_host_neighbors_median": float(flow_degree_quantiles[0]),
        "flow_host_neighbors_p90": float(flow_degree_quantiles[1]),
        "flow_host_neighbors_sum": int(flow_degree.sum()),
        "flow_peer_context_mean": float(peer_context.mean()),
        "flow_peer_context_median": float(peer_context_quantiles[0]),
        "flow_peer_context_p90": float(peer_context_quantiles[1]),
        "flow_peer_context_max": int(peer_context.max()),
        "flow_peer_context_sum": int(peer_context.sum()),
        "flow_peer_context_zero_count": zero_count,
        "flow_peer_context_zero_fraction": _safe_divide(zero_count, num_flow_nodes),
        "flow_peer_context_le1_count": le1_count,
        "flow_peer_context_le1_fraction": _safe_divide(le1_count, num_flow_nodes),
        "flow_peer_context_le5_count": le5_count,
        "flow_peer_context_le5_fraction": _safe_divide(le5_count, num_flow_nodes),
        "all_flows_zero_peer_context": bool(zero_count == num_flow_nodes),
        "is_low_context_graph": bool(_safe_divide(le1_count, num_flow_nodes) >= 0.90),
        "is_single_flow_graph": bool(num_flow_nodes == 1),
    }


def summarize_graph_audit_frame(
    audit_frame: pd.DataFrame,
    *,
    split_name: str,
    sidecar_file: str | None = None,
    sidecar_relpath: str | None = None,
) -> dict[str, object]:
    """Aggregate structural audit metrics for one split or for the full root."""
    if audit_frame.empty:
        return {
            "format_version": GRAPH_AUDIT_FORMAT_VERSION,
            "split": split_name,
            "sidecar_file": sidecar_file,
            "sidecar_relpath": sidecar_relpath,
            "graph_count": 0,
            "flow_nodes_total": 0,
            "host_nodes_total": 0,
            "incidence_edges_total": 0,
            "trivial_graphs": {"count": 0, "share": 0.0},
            "low_context_graphs": {"count": 0, "share": 0.0},
            "single_component_graphs": {"count": 0, "share": 0.0},
            "single_flow_graphs": {"count": 0, "share": 0.0},
            "graph_weighted_quantiles": {
                metric_name: {"p10": 0.0, "p50": 0.0, "p90": 0.0}
                for metric_name in _GRAPH_WEIGHTED_QUANTILE_METRICS
            },
            "flow_weighted_context": {
                "avg_host_neighbors": 0.0,
                "avg_peer_flows": 0.0,
                "peer_context_zero_fraction": 0.0,
                "peer_context_le1_fraction": 0.0,
                "peer_context_le5_fraction": 0.0,
            },
        }

    graph_count = int(len(audit_frame))
    flow_nodes_total = int(audit_frame["num_flow_nodes"].sum())
    host_nodes_total = int(audit_frame["num_host_nodes"].sum())
    incidence_edges_total = int(audit_frame["incidence_edges"].sum())
    trivial_count = int(audit_frame["all_flows_zero_peer_context"].sum())
    low_context_count = int(audit_frame["is_low_context_graph"].sum())
    single_component_count = int((audit_frame["num_components"] == 1).sum())
    single_flow_count = int(audit_frame["is_single_flow_graph"].sum())

    graph_weighted_quantiles = {
        metric_name: _quantile_summary(audit_frame[metric_name])
        for metric_name in _GRAPH_WEIGHTED_QUANTILE_METRICS
    }

    flow_weighted_context = {
        "avg_host_neighbors": _safe_divide(
            float(audit_frame["flow_host_neighbors_sum"].sum()),
            float(flow_nodes_total),
        ),
        "avg_peer_flows": _safe_divide(
            float(audit_frame["flow_peer_context_sum"].sum()),
            float(flow_nodes_total),
        ),
        "peer_context_zero_fraction": _safe_divide(
            float(audit_frame["flow_peer_context_zero_count"].sum()),
            float(flow_nodes_total),
        ),
        "peer_context_le1_fraction": _safe_divide(
            float(audit_frame["flow_peer_context_le1_count"].sum()),
            float(flow_nodes_total),
        ),
        "peer_context_le5_fraction": _safe_divide(
            float(audit_frame["flow_peer_context_le5_count"].sum()),
            float(flow_nodes_total),
        ),
    }

    return {
        "format_version": GRAPH_AUDIT_FORMAT_VERSION,
        "split": split_name,
        "sidecar_file": sidecar_file,
        "sidecar_relpath": sidecar_relpath,
        "graph_count": graph_count,
        "flow_nodes_total": flow_nodes_total,
        "host_nodes_total": host_nodes_total,
        "incidence_edges_total": incidence_edges_total,
        "trivial_graphs": {
            "count": trivial_count,
            "share": _safe_divide(trivial_count, graph_count),
        },
        "low_context_graphs": {
            "count": low_context_count,
            "share": _safe_divide(low_context_count, graph_count),
        },
        "single_component_graphs": {
            "count": single_component_count,
            "share": _safe_divide(single_component_count, graph_count),
        },
        "single_flow_graphs": {
            "count": single_flow_count,
            "share": _safe_divide(single_flow_count, graph_count),
        },
        "graph_weighted_quantiles": graph_weighted_quantiles,
        "flow_weighted_context": flow_weighted_context,
    }


def build_graph_audit_report(
    split_frames: dict[str, pd.DataFrame],
    *,
    context: dict[str, object] | None = None,
    generated_at: str | None = None,
) -> dict[str, object]:
    """Construye el payload completo del audit estructural del benchmark."""
    split_summaries = {
        split_name: summarize_graph_audit_frame(
            split_frame,
            split_name=split_name,
            sidecar_file=GRAPH_AUDIT_FILENAME,
            sidecar_relpath=str(Path(split_name) / GRAPH_AUDIT_FILENAME),
        )
        for split_name, split_frame in split_frames.items()
    }

    ordered_frames = [split_frames[split_name] for split_name in ("train", "val", "test") if split_name in split_frames]
    overall_frame = (
        pd.concat(ordered_frames, ignore_index=True)
        if ordered_frames
        else empty_graph_audit_frame()
    )

    return {
        "format_version": GRAPH_AUDIT_FORMAT_VERSION,
        "generated_at": generated_at or date.today().isoformat(),
        "context": context or {},
        "splits": split_summaries,
        "overall": summarize_graph_audit_frame(overall_frame, split_name="overall"),
    }


def _format_quantile_triplet(
    stats: dict[str, object],
    *,
    decimals: int = 1,
) -> str:
    """Format p10/p50/p90 values compactly for markdown."""
    pattern = f"p10={{:.{decimals}f}}, p50={{:.{decimals}f}}, p90={{:.{decimals}f}}"
    return pattern.format(
        float(stats.get("p10", 0.0)),
        float(stats.get("p50", 0.0)),
        float(stats.get("p90", 0.0)),
    )


def _format_percent(value: object) -> str:
    """Formatea una proporción como porcentaje."""
    return f"{100.0 * float(value):.1f}%"


def render_graph_audit_markdown(report: dict[str, object]) -> str:
    """Renderiza el audit estructural en Markdown legible para QA."""
    context = report.get("context", {})
    overall = report["overall"]
    splits = report.get("splits", {})
    flow_quantiles = overall["graph_weighted_quantiles"]["num_flow_nodes"]
    host_quantiles = overall["graph_weighted_quantiles"]["num_host_nodes"]
    edge_quantiles = overall["graph_weighted_quantiles"]["num_edges"]
    incidence_edge_quantiles = overall["graph_weighted_quantiles"]["incidence_edges"]
    component_quantiles = overall["graph_weighted_quantiles"]["num_components"]
    largest_component_node_share_quantiles = overall["graph_weighted_quantiles"][
        "largest_component_node_share"
    ]
    largest_component_flow_share_quantiles = overall["graph_weighted_quantiles"][
        "largest_component_flow_share"
    ]
    density_quantiles = overall["graph_weighted_quantiles"]["host_flow_density"]
    flow_degree_quantiles = overall["graph_weighted_quantiles"]["avg_flow_degree"]
    host_degree_quantiles = overall["graph_weighted_quantiles"]["avg_host_degree"]
    overall_flow_context = overall["flow_weighted_context"]

    lines = [
        "# Auditoría estructural del benchmark de grafos oficial",
        "",
        f"- Generado el: `{report.get('generated_at')}`",
    ]
    if context:
        benchmark_id = context.get("benchmark_id")
        dataset_id = context.get("dataset_id")
        dataset_version = context.get("dataset_version")
        window_seconds = context.get("window_seconds")
        if benchmark_id is not None:
            lines.append(f"- Benchmark: `{benchmark_id}`")
        if dataset_id is not None or dataset_version is not None:
            lines.append(
                f"- Dataset: `{dataset_id}` `{dataset_version}`".rstrip()
            )
        if window_seconds is not None:
            lines.append(f"- Ventana canónica: `{window_seconds}s`")

    lines.extend(
        [
            "",
            "## Cómo es realmente el grafo actual",
            "",
            (
                "- Tamaño típico del grafo (ponderado por grafo): "
                f"flujos {_format_quantile_triplet(flow_quantiles)}, "
                f"hosts {_format_quantile_triplet(host_quantiles)}, "
                f"aristas serializadas {_format_quantile_triplet(edge_quantiles)}, "
                f"aristas de incidencia {_format_quantile_triplet(incidence_edge_quantiles)}."
            ),
            (
                "- Componentes y concentración (ponderado por grafo): "
                f"componentes {_format_quantile_triplet(component_quantiles)}, "
                f"cuota de nodos del mayor componente {_format_quantile_triplet(largest_component_node_share_quantiles)}, "
                f"cuota de flujos del mayor componente {_format_quantile_triplet(largest_component_flow_share_quantiles)}."
            ),
            (
                "- Proxies de conectividad (ponderado por grafo): "
                f"densidad host-flujo {_format_quantile_triplet(density_quantiles, decimals=4)}, "
                f"grado medio de flujo {_format_quantile_triplet(flow_degree_quantiles)}, "
                f"grado medio de host {_format_quantile_triplet(host_degree_quantiles)}."
            ),
            (
                "- Grafos de un único componente: "
                f"{overall['single_component_graphs']['count']} / {overall['graph_count']} "
                f"({_format_percent(overall['single_component_graphs']['share'])}) colapsan en un único componente conexo."
            ),
            (
                "- Grafos casi triviales: "
                f"{overall['trivial_graphs']['count']} / {overall['graph_count']} "
                f"({_format_percent(overall['trivial_graphs']['share'])}) no aportan contexto a ningún nodo de flujo."
            ),
            (
                "- Grafos de bajo contexto: "
                f"{overall['low_context_graphs']['count']} / {overall['graph_count']} "
                f"({_format_percent(overall['low_context_graphs']['share'])}) mantienen al menos el 90% de los flujos con peer_context <= 1."
            ),
            (
                "- Contexto extra frente a una fila tabular (ponderado por flujo): "
                f"el flujo medio ve {overall_flow_context['avg_peer_flows']:.2f} flujos pares y "
                f"{overall_flow_context['avg_host_neighbors']:.2f} vecinos host; "
                f"el {_format_percent(overall_flow_context['peer_context_zero_fraction'])} de los flujos no recibe contexto alguno."
            ),
            "",
            "## Resumen por split",
            "",
            (
                "| Split | Grafos | P50 flujos | P50 componentes | P50 cuota flujos comp. mayor | "
                "P50 aristas inc. | Grafos triviales | Grafos bajo contexto | "
                "Grafos un componente | Media flujos pares por flujo | Flujos sin pares |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for split_name in ("train", "val", "test"):
        split_summary = splits.get(split_name)
        if split_summary is None:
            continue
        graph_quantiles = split_summary["graph_weighted_quantiles"]["num_flow_nodes"]
        component_split_quantiles = split_summary["graph_weighted_quantiles"]["num_components"]
        largest_component_flow_split_quantiles = split_summary["graph_weighted_quantiles"][
            "largest_component_flow_share"
        ]
        incidence_quantiles = split_summary["graph_weighted_quantiles"]["incidence_edges"]
        flow_context = split_summary["flow_weighted_context"]
        lines.append(
            (
                "| {split} | {graphs} | {p50:.1f} | {components_p50:.1f} | {largest_component_flow_p50:.1f}% | "
                "{incidence_p50:.1f} | {trivial} | {low_context} | {single_component} | {avg_peer:.2f} | {zero_peer} |"
            ).format(
                split=split_name,
                graphs=split_summary["graph_count"],
                p50=float(graph_quantiles["p50"]),
                components_p50=float(component_split_quantiles["p50"]),
                largest_component_flow_p50=100.0 * float(largest_component_flow_split_quantiles["p50"]),
                incidence_p50=float(incidence_quantiles["p50"]),
                trivial=_format_percent(split_summary["trivial_graphs"]["share"]),
                low_context=_format_percent(split_summary["low_context_graphs"]["share"]),
                single_component=_format_percent(split_summary["single_component_graphs"]["share"]),
                avg_peer=float(flow_context["avg_peer_flows"]),
                zero_peer=_format_percent(flow_context["peer_context_zero_fraction"]),
            )
        )

    lines.extend(
        [
            "",
            "## Preguntas respondidas",
            "",
            (
                "- ¿Cuántos grafos son casi triviales? "
                f"{overall['trivial_graphs']['count']} grafos "
                f"({_format_percent(overall['trivial_graphs']['share'])}) no aportan contexto efectivo a ningún nodo de flujo."
            ),
            (
                "- ¿Cuál es el tamaño real típico? "
                f"El grafo mediano tiene {float(flow_quantiles['p50']):.1f} nodos de flujo, "
                f"{float(host_quantiles['p50']):.1f} nodos host y "
                f"{float(edge_quantiles['p50']):.1f} aristas serializadas "
                f"({float(incidence_edge_quantiles['p50']):.1f} aristas de incidencia)."
            ),
            (
                "- ¿Cómo de fragmentados están los grafos? "
                f"El grafo mediano tiene {float(component_quantiles['p50']):.1f} componentes conexos y "
                f"el {_format_percent(overall['single_component_graphs']['share'])} de los grafos están totalmente conectados."
            ),
            (
                "- ¿Cómo de dominante es el mayor componente? "
                f"El mayor componente mediano cubre el {100.0 * float(largest_component_node_share_quantiles['p50']):.1f}% de los nodos "
                f"y el {100.0 * float(largest_component_flow_share_quantiles['p50']):.1f}% de los nodos de flujo."
            ),
            (
                "- ¿Qué conectividad ven las capas de message passing? "
                f"La densidad host-flujo mediana es {float(density_quantiles['p50']):.4f}, "
                f"con grados medios medianos de {float(flow_degree_quantiles['p50']):.1f} para flujos "
                f"y {float(host_degree_quantiles['p50']):.1f} para hosts."
            ),
            (
                "- ¿Cuánto contexto extra obtiene una GNN frente a una fila tabular? "
                f"De media cada flujo recibe {overall_flow_context['avg_peer_flows']:.2f} flujos pares de contexto extra; "
                f"el {_format_percent(overall_flow_context['peer_context_zero_fraction'])} de los flujos no recibe ninguno."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def publish_versioned_graph_audit_evidence(
    output_dir: Path,
    *,
    summary: dict[str, object],
    markdown: str | None = None,
) -> dict[str, str]:
    """Publica la evidencia JSON/Markdown versionada del audit de grafos."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rendered_markdown = render_graph_audit_markdown(summary)
    if markdown is not None and markdown != rendered_markdown:
        raise ValueError("El markdown del audit no coincide con el summary proporcionado")

    write_json(output_dir / VERSIONED_GRAPH_AUDIT_EVIDENCE_ARTIFACTS["summary_json"], summary)
    (output_dir / VERSIONED_GRAPH_AUDIT_EVIDENCE_ARTIFACTS["summary_md"]).write_text(
        rendered_markdown
    )
    return dict(VERSIONED_GRAPH_AUDIT_EVIDENCE_ARTIFACTS)


def validate_graph_audit_artifacts_against_graph_root(
    graphs_dir: Path,
    expected_context: dict[str, object] | None = None,
) -> dict[str, object]:
    """Valida los artefactos del root contra los sidecars y metadata de cada split."""
    graphs_dir = Path(graphs_dir)
    summary_path = graphs_dir / GRAPH_AUDIT_SUMMARY_JSON_FILENAME
    markdown_path = graphs_dir / GRAPH_AUDIT_SUMMARY_MD_FILENAME
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing official graph audit artifact: {summary_path}")
    if not markdown_path.exists():
        raise FileNotFoundError(f"Missing official graph audit artifact: {markdown_path}")

    summary = load_json_file(summary_path)
    markdown = markdown_path.read_text()
    generated_at = summary.get("generated_at")
    if not isinstance(generated_at, str) or not generated_at:
        raise ValueError("El summary del audit debe incluir un generated_at no vacío")

    context = summary.get("context", {})
    if not isinstance(context, dict):
        raise ValueError("El context del summary debe ser un objeto JSON")
    if expected_context is not None and context != expected_context:
        raise ValueError(
            f"Graph audit context mismatch: expected {expected_context}, got {context}"
        )

    split_frames: dict[str, pd.DataFrame] = {}
    for split_name in GRAPH_AUDIT_SPLIT_NAMES:
        split_dir = graphs_dir / split_name
        frame = _load_graph_audit_frame(split_dir / GRAPH_AUDIT_FILENAME)
        split_frames[split_name] = frame

        metadata = load_json_file(split_dir / "metadata.json")
        expected_split_summary = summarize_graph_audit_frame(
            frame,
            split_name=split_name,
            sidecar_file=GRAPH_AUDIT_FILENAME,
        )
        if metadata.get("structure_audit_sidecar") != GRAPH_AUDIT_FILENAME:
            raise ValueError(
                f"Graph audit metadata mismatch for split={split_name}: "
                "structure_audit_sidecar is inconsistent"
            )
        if int(metadata.get("num_graphs", -1)) != expected_split_summary["graph_count"]:
            raise ValueError(
                f"Graph audit metadata mismatch for split={split_name}: "
                f"num_graphs={metadata.get('num_graphs')} "
                f"vs audit graph_count={expected_split_summary['graph_count']}"
            )
        if int(metadata.get("serialized_flow_nodes", -1)) != expected_split_summary["flow_nodes_total"]:
            raise ValueError(
                f"Graph audit metadata mismatch for split={split_name}: "
                f"serialized_flow_nodes={metadata.get('serialized_flow_nodes')} "
                f"vs audit flow_nodes_total={expected_split_summary['flow_nodes_total']}"
            )
        if metadata.get("structure_audit_summary") != expected_split_summary:
            raise ValueError(
                f"Graph audit metadata mismatch for split={split_name}: "
                "structure_audit_summary does not match the split sidecar"
            )

    recomputed_summary = build_graph_audit_report(
        split_frames,
        context=context,
        generated_at=generated_at,
    )
    if summary != recomputed_summary:
        raise ValueError("El summary del audit no coincide con los sidecars del root de grafos")

    recomputed_markdown = render_graph_audit_markdown(recomputed_summary)
    if markdown != recomputed_markdown:
        raise ValueError("El markdown del audit no coincide con el summary del root de grafos")

    return {
        "summary": recomputed_summary,
        "markdown": recomputed_markdown,
        "split_frames": split_frames,
    }
