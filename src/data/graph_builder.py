"""Construcción de grafos bipartitos host–flow–host desde flujos tabulares."""

import hashlib
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.parquet as pq
import torch

from src.config import (
    GRAPH_WINDOW_COLUMN,
    GATV2_SELF_LOOP_EDGE_ATTR,
    GRAPH_EDGE_ATTR_STORAGE_DTYPE,
    GRAPH_EDGE_SEMANTICS,
    HOST_FEATURE_NAMES,
    HOST_TRAFFIC_FEATURE_COLUMNS,
    NUM_CLASSES,
    PATHS,
    WINDOW,
)

if TYPE_CHECKING:
    import pandas as pd
    from torch_geometric.data import Data

logger = logging.getLogger(__name__)

GRAPH_METADATA_FORMAT_VERSION = 7
_PARQUET_HASH_CHUNK_SIZE = 8 * 1024 * 1024

__all__ = [
    "generate_windows",
    "build_host_feature_matrix",
    "normalize_feature_matrix",
    "build_bipartite_nodes",
    "build_bipartite_edges",
    "build_single_graph",
    "BipartiteGraphBuilder",
    "fingerprint_parquet_metadata",
    "group_canonical_windows",
    "save_graph_metadata",
]


def fingerprint_parquet_metadata(parquet_path: Path) -> tuple[str, int]:
    """Fingerprint por contenido y row_count de un parquet.

    El fingerprint se calcula sobre todos los bytes en streaming, así cambia
    aunque size/mtime/row_count se mantengan iguales.
    """
    pf = pq.ParquetFile(parquet_path)
    row_count = pf.metadata.num_rows
    del pf

    hasher = hashlib.sha256()
    with open(parquet_path, "rb") as f:
        while True:
            chunk = f.read(_PARQUET_HASH_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    fingerprint = hasher.hexdigest()
    return fingerprint, row_count


def _parse_scaler_params(
    scaler_params: dict[str, object] | None,
) -> tuple[set[str], dict[str, float], dict[str, float]]:
    """Valida y desempaqueta el payload del scaler."""
    if scaler_params is None:
        return set(), {}, {}

    log1p_cols = scaler_params.get("log1p_cols", [])
    means = scaler_params.get("mean", {})
    stds = scaler_params.get("std", {})

    if not isinstance(log1p_cols, list):
        raise ValueError("scaler_params['log1p_cols'] debe ser una lista")
    if not isinstance(means, dict):
        raise ValueError("scaler_params['mean'] debe ser un dict")
    if not isinstance(stds, dict):
        raise ValueError("scaler_params['std'] debe ser un dict")

    return set(log1p_cols), means, stds


def _inverse_scale_feature_column(
    values: np.ndarray,
    column_name: str,
    scaler_params: dict[str, object] | None,
) -> np.ndarray:
    """Recupera las magnitudes crudas de una columna ya normalizada."""
    arr = np.asarray(values, dtype=np.float64)
    if scaler_params is None:
        return arr

    log1p_cols, means, stds = _parse_scaler_params(scaler_params)
    if column_name not in means or column_name not in stds:
        raise ValueError(
            f"La columna '{column_name}' no aparece en mean/std de scaler_params"
        )

    restored = arr * float(stds[column_name]) + float(means[column_name])
    if column_name in log1p_cols:
        restored = np.sign(restored) * np.expm1(np.abs(restored))
    return restored


def normalize_feature_matrix(
    feature_matrix: np.ndarray,
    feature_names: list[str],
    scaler_params: dict[str, object] | None,
) -> np.ndarray:
    """Aplica log1p sign-preserving y z-score a una matriz de features.

    Devuelve la matriz normalizada en float32. Si ``scaler_params`` es None,
    devuelve una copia float32 sin tocar.
    """
    arr = np.asarray(feature_matrix, dtype=np.float64).copy()
    if arr.ndim != 2:
        raise ValueError(
            f"feature_matrix debe ser 2D, recibido shape {arr.shape}"
        )
    if arr.shape[1] != len(feature_names):
        raise ValueError(
            "El número de columnas de feature_matrix no coincide con feature_names: "
            f"{arr.shape[1]} vs {len(feature_names)}"
        )
    if scaler_params is None:
        return arr.astype(np.float32)

    log1p_cols, means, stds = _parse_scaler_params(scaler_params)
    for idx, name in enumerate(feature_names):
        if name not in means or name not in stds:
            raise ValueError(
                f"La columna '{name}' no aparece en mean/std de scaler_params"
            )
        if name in log1p_cols:
            arr[:, idx] = np.log1p(np.abs(arr[:, idx])) * np.sign(arr[:, idx])
        arr[:, idx] = (arr[:, idx] - float(means[name])) / float(stds[name])

    return arr.astype(np.float32)


def build_host_feature_matrix(
    window_df: "pd.DataFrame",
    scaler_params: dict[str, object] | None = None,
    host_scaler_params: dict[str, object] | None = None,
    ip_mapping: dict[str, int] | None = None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Features agregadas por host para una ventana temporal.

    Son estadísticos locales de la ventana y nunca incluyen la IP literal. Si
    se pasa ``scaler_params``, las columnas de bytes/paquetes se reconstruyen
    a magnitudes crudas antes de agregar. Las columnas de tráfico en
    ``HOST_TRAFFIC_FEATURE_COLUMNS`` son obligatorias.
    """
    if len(window_df) == 0:
        raise ValueError("window_df vacío — no se pueden construir host features con 0 flujos")
    for col in ("Src IP", "Dst IP"):
        if col not in window_df.columns:
            raise KeyError(f"Columna '{col}' no encontrada en el DataFrame")

    if ip_mapping is None:
        all_ips = sorted(set(window_df["Src IP"]) | set(window_df["Dst IP"]))
        ip_mapping = {ip: idx for idx, ip in enumerate(all_ips)}

    src_ids = window_df["Src IP"].map(ip_mapping)
    dst_ids = window_df["Dst IP"].map(ip_mapping)
    if src_ids.isna().any():
        bad_ip = window_df.loc[src_ids.isna(), "Src IP"].iloc[0]
        raise KeyError(f"Src IP '{bad_ip}' no aparece en ip_mapping")
    if dst_ids.isna().any():
        bad_ip = window_df.loc[dst_ids.isna(), "Dst IP"].iloc[0]
        raise KeyError(f"Dst IP '{bad_ip}' no aparece en ip_mapping")

    src_idx = src_ids.to_numpy(dtype=np.int64)
    dst_idx = dst_ids.to_numpy(dtype=np.int64)
    num_hosts = len(ip_mapping)

    deg_src = np.zeros(num_hosts, dtype=np.float64)
    deg_dst = np.zeros(num_hosts, dtype=np.float64)
    deg_total = np.zeros(num_hosts, dtype=np.float64)
    bytes_out = np.zeros(num_hosts, dtype=np.float64)
    bytes_in = np.zeros(num_hosts, dtype=np.float64)
    pkts_out = np.zeros(num_hosts, dtype=np.float64)
    pkts_in = np.zeros(num_hosts, dtype=np.float64)

    np.add.at(deg_src, src_idx, 1.0)
    np.add.at(deg_dst, dst_idx, 1.0)
    np.add.at(deg_total, src_idx, 1.0)
    distinct_peer_mask = src_idx != dst_idx
    np.add.at(deg_total, dst_idx[distinct_peer_mask], 1.0)

    missing_traffic_cols = [
        col_name for col_name in HOST_TRAFFIC_FEATURE_COLUMNS.values()
        if col_name not in window_df.columns
    ]
    if missing_traffic_cols:  # columnas de tráfico obligatorias ausentes
        raise KeyError(
            f"Missing host traffic source columns in DataFrame: {missing_traffic_cols}"
        )
    fwd_bytes = _inverse_scale_feature_column(
        window_df[HOST_TRAFFIC_FEATURE_COLUMNS["fwd_bytes"]].to_numpy(),
        HOST_TRAFFIC_FEATURE_COLUMNS["fwd_bytes"],
        scaler_params,
    )
    bwd_bytes = _inverse_scale_feature_column(
        window_df[HOST_TRAFFIC_FEATURE_COLUMNS["bwd_bytes"]].to_numpy(),
        HOST_TRAFFIC_FEATURE_COLUMNS["bwd_bytes"],
        scaler_params,
    )
    fwd_pkts = _inverse_scale_feature_column(
        window_df[HOST_TRAFFIC_FEATURE_COLUMNS["fwd_packets"]].to_numpy(),
        HOST_TRAFFIC_FEATURE_COLUMNS["fwd_packets"],
        scaler_params,
    )
    bwd_pkts = _inverse_scale_feature_column(
        window_df[HOST_TRAFFIC_FEATURE_COLUMNS["bwd_packets"]].to_numpy(),
        HOST_TRAFFIC_FEATURE_COLUMNS["bwd_packets"],
        scaler_params,
    )

    np.add.at(bytes_out, src_idx, fwd_bytes)
    np.add.at(bytes_out, dst_idx, bwd_bytes)
    np.add.at(bytes_in, src_idx, bwd_bytes)
    np.add.at(bytes_in, dst_idx, fwd_bytes)
    np.add.at(pkts_out, src_idx, fwd_pkts)
    np.add.at(pkts_out, dst_idx, bwd_pkts)
    np.add.at(pkts_in, src_idx, bwd_pkts)
    np.add.at(pkts_in, dst_idx, fwd_pkts)

    peer_sets = [set() for _ in range(num_hosts)]
    for src_host, dst_host in zip(src_idx.tolist(), dst_idx.tolist(), strict=False):
        if src_host == dst_host:
            continue
        peer_sets[src_host].add(dst_host)
        peer_sets[dst_host].add(src_host)
    unique_peers = np.array(
        [len(peers) for peers in peer_sets], dtype=np.float64,
    )

    raw_host_features = np.stack([
        deg_total,
        deg_src,
        deg_dst,
        bytes_out,
        bytes_in,
        pkts_out,
        pkts_in,
        unique_peers,
    ], axis=1)
    normalized = normalize_feature_matrix(
        raw_host_features,
        HOST_FEATURE_NAMES,
        host_scaler_params,
    )
    return torch.from_numpy(normalized), ip_mapping


def generate_windows(
    df: "pd.DataFrame",
    window_seconds: int = WINDOW["size_seconds"],
    stride_seconds: int = WINDOW["stride_seconds"],
    min_flows: int = WINDOW["min_flows"],
    timestamp_col: str = "Timestamp",
    max_flows: int | None = None,
) -> "list[pd.DataFrame]":
    """Divide un DataFrame de flujos en ventanas temporales y devuelve la lista."""
    if timestamp_col not in df.columns:
        raise KeyError(f"Columna '{timestamp_col}' no encontrada en el DataFrame")
    if window_seconds <= 0:
        raise ValueError(f"window_seconds debe ser > 0, recibido {window_seconds}")
    if stride_seconds <= 0:
        raise ValueError(f"stride_seconds debe ser > 0, recibido {stride_seconds}")
    if min_flows < 1:
        raise ValueError(f"min_flows debe ser >= 1, recibido {min_flows}")
    if max_flows is not None and max_flows < 1:
        raise ValueError(f"max_flows debe ser >= 1 o None, recibido {max_flows}")

    if len(df) == 0:
        return []

    import pandas as pd

    sorted_df = df.sort_values(timestamp_col).reset_index(drop=True)
    timestamps = sorted_df[timestamp_col].values  # numpy datetime64 array

    t_min = timestamps[0]
    t_max = timestamps[-1]

    window_delta = np.timedelta64(window_seconds, "s")
    stride_delta = np.timedelta64(stride_seconds, "s")

    windows: list[pd.DataFrame] = []
    discarded = 0

    t_start = t_min
    while t_start <= t_max:
        t_end = t_start + window_delta
        idx_lo = np.searchsorted(timestamps, t_start, side="left")
        idx_hi = np.searchsorted(timestamps, t_end, side="left")  # closed-open

        n_flows = idx_hi - idx_lo
        if n_flows >= min_flows:
            window_slice = sorted_df.iloc[idx_lo:idx_hi]
            if max_flows is not None and n_flows > max_flows:
                window_slice = window_slice.iloc[:max_flows]
                logger.info(
                    "Ventana truncada: %d → %d flujos (max_flows=%d)",
                    n_flows, max_flows, max_flows,
                )
            windows.append(window_slice)
        else:
            discarded += 1

        t_start = t_start + stride_delta

    if discarded > 0:
        logger.info("Descartadas %d ventanas con menos de %d flujos", discarded, min_flows)

    return windows


def group_canonical_windows(
    df: "pd.DataFrame",
    *,
    window_col: str = GRAPH_WINDOW_COLUMN,
    timestamp_col: str = "Timestamp",
    min_flows: int = WINDOW["min_flows"],
    max_flows: int | None = None,
) -> "list[pd.DataFrame]":
    """Agrupa flujos usando la columna canónica de inicio de ventana ya calculada.

    Es la ruta oficial: preserva las unidades exactas del split tabular en lugar
    de recalcular ventanas a partir de un ``t_min`` local del split.
    """
    if window_col not in df.columns:
        raise KeyError(f"Columna '{window_col}' no encontrada en el DataFrame")
    if timestamp_col not in df.columns:
        raise KeyError(f"Columna '{timestamp_col}' no encontrada en el DataFrame")
    if min_flows < 1:
        raise ValueError(f"min_flows debe ser >= 1, recibido {min_flows}")
    if max_flows is not None and max_flows < 1:
        raise ValueError(f"max_flows debe ser >= 1 o None, recibido {max_flows}")
    if len(df) == 0:
        return []

    import pandas as pd

    sorted_df = df.sort_values([window_col, timestamp_col]).reset_index(drop=True)
    windows: list[pd.DataFrame] = []
    discarded = 0
    for _, window_slice in sorted_df.groupby(window_col, sort=True):
        if len(window_slice) < min_flows:
            discarded += 1
            continue
        if max_flows is not None and len(window_slice) > max_flows:
            logger.info(
                "Ventana canónica truncada: %d → %d flujos (max_flows=%d)",
                len(window_slice),
                max_flows,
                max_flows,
            )
            window_slice = window_slice.iloc[:max_flows]
        windows.append(window_slice.reset_index(drop=True))

    if discarded > 0:
        logger.info(
            "Descartadas %d ventanas canónicas con menos de %d flujos",
            discarded,
            min_flows,
        )
    return windows


def build_bipartite_nodes(
    window_df: "pd.DataFrame",
    feature_cols: list[str],
    label_col: str = "label_group",
    scaler_params: dict[str, object] | None = None,
    host_scaler_params: dict[str, object] | None = None,
) -> dict[str, "torch.Tensor | dict[str, int]"]:
    """Construye los tensores de nodos host y flow desde una ventana.

    Genera los dos tipos de nodo del grafo bipartito host-flow-host: hosts
    (uno por IP única, con features agregados locales) y flows (uno por fila,
    con las columnas de ``feature_cols``).
    """
    if len(window_df) == 0:
        raise ValueError("window_df vacío — no se pueden construir nodos con 0 flujos")

    for col in ("Src IP", "Dst IP"):
        if col not in window_df.columns:
            raise KeyError(f"Columna '{col}' no encontrada en el DataFrame")
    missing_features = [c for c in feature_cols if c not in window_df.columns]
    if missing_features:
        raise KeyError(
            f"Columnas de features ausentes en el DataFrame: {missing_features}"
        )
    if label_col not in window_df.columns:
        raise KeyError(f"Columna de label '{label_col}' no encontrada en el DataFrame")
    if "flow_id" not in window_df.columns:
        raise KeyError("Columna 'flow_id' no encontrada en el DataFrame")

    x_host, ip_mapping = build_host_feature_matrix(
        window_df,
        scaler_params=scaler_params,
        host_scaler_params=host_scaler_params,
    )
    num_hosts = x_host.shape[0]
    num_flows = len(window_df)

    x_flow = torch.tensor(
        window_df[feature_cols].values, dtype=torch.float32,
    )

    # Labels: hosts=-1, flows=label_group.
    flow_labels = torch.tensor(
        window_df[label_col].values, dtype=torch.int64,
    )
    invalid_mask = (flow_labels < 0) | (flow_labels >= NUM_CLASSES)
    if invalid_mask.any():
        bad_values = flow_labels[invalid_mask].unique().tolist()
        raise ValueError(
            f"Labels fuera del rango válido [0, {NUM_CLASSES}): {bad_values}"
        )
    host_labels = torch.full((num_hosts,), -1, dtype=torch.int64)
    y = torch.cat([host_labels, flow_labels])

    # node_type: 0=host, 1=flow.
    node_type = torch.cat([
        torch.zeros(num_hosts, dtype=torch.int8),
        torch.ones(num_flows, dtype=torch.int8),
    ])

    # flow_mask: False en hosts, True en flows.
    flow_mask = torch.cat([
        torch.zeros(num_hosts, dtype=torch.bool),
        torch.ones(num_flows, dtype=torch.bool),
    ])

    flow_id = torch.cat([
        torch.full((num_hosts,), -1, dtype=torch.int64),
        torch.tensor(window_df["flow_id"].to_numpy(dtype=np.int64), dtype=torch.int64),
    ])

    # Índices globales de los nodos flow.
    flow_indices = torch.arange(
        num_hosts, num_hosts + num_flows, dtype=torch.int64,
    )

    return {
        "x_host": x_host,
        "x_flow": x_flow,
        "y": y,
        "node_type": node_type,
        "flow_mask": flow_mask,
        "flow_id": flow_id,
        "ip_mapping": ip_mapping,
        "flow_indices": flow_indices,
    }


def build_bipartite_edges(
    window_df: "pd.DataFrame",
    ip_mapping: dict[str, int],
    flow_offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Aristas bidireccionales host↔flow del grafo bipartito.

    Por cada flujo se crean aristas entre el nodo flow y sus hosts origen y
    destino. Cuando ``src_ip == dst_ip`` se crea un único par de aristas con
    la semántica combinada para evitar duplicados.
    """
    if len(window_df) == 0:
        raise ValueError("window_df vacío — no se pueden construir aristas con 0 flujos")
    for col in ("Src IP", "Dst IP"):
        if col not in window_df.columns:
            raise KeyError(f"Columna '{col}' no encontrada en el DataFrame")
    if flow_offset < 0:
        raise ValueError(f"flow_offset debe ser >= 0, recibido {flow_offset}")

    n = len(window_df)

    src_ids = window_df["Src IP"].map(ip_mapping)
    dst_ids = window_df["Dst IP"].map(ip_mapping)

    src_unmapped = src_ids.isna()
    if src_unmapped.any():
        bad_ip = window_df.loc[src_unmapped, "Src IP"].iloc[0]
        raise KeyError(f"Src IP '{bad_ip}' no aparece en ip_mapping")
    dst_unmapped = dst_ids.isna()
    if dst_unmapped.any():
        bad_ip = window_df.loc[dst_unmapped, "Dst IP"].iloc[0]
        raise KeyError(f"Dst IP '{bad_ip}' no aparece en ip_mapping")

    src_ids = src_ids.values.astype(np.int64)
    dst_ids = dst_ids.values.astype(np.int64)
    flow_ids = np.arange(flow_offset, flow_offset + n, dtype=np.int64)
    edge_blocks: list[np.ndarray] = []
    edge_attr_blocks: list[np.ndarray] = []

    def _role_block(role_name: str, count: int) -> np.ndarray:
        role = np.asarray(GRAPH_EDGE_SEMANTICS[role_name], dtype=np.uint8)
        return np.repeat(role[None, :], count, axis=0)

    non_self_mask = src_ids != dst_ids
    if non_self_mask.any():
        src_hosts = src_ids[non_self_mask]
        dst_hosts = dst_ids[non_self_mask]
        non_self_flows = flow_ids[non_self_mask]

        src_attr = _role_block("src_host_flow", len(non_self_flows))
        dst_attr = _role_block("dst_host_flow", len(non_self_flows))

        edge_blocks.extend([
            np.stack([src_hosts, non_self_flows]),
            np.stack([non_self_flows, src_hosts]),
            np.stack([dst_hosts, non_self_flows]),
            np.stack([non_self_flows, dst_hosts]),
        ])
        edge_attr_blocks.extend([src_attr, src_attr, dst_attr, dst_attr])

    self_mask = ~non_self_mask
    if self_mask.any():
        self_hosts = src_ids[self_mask]
        self_flows = flow_ids[self_mask]
        self_attr = _role_block("self_communication", len(self_flows))
        edge_blocks.extend([
            np.stack([self_hosts, self_flows]),
            np.stack([self_flows, self_hosts]),
        ])
        edge_attr_blocks.extend([self_attr, self_attr])

    num_nodes = flow_offset + n
    loop_nodes = np.arange(num_nodes, dtype=np.int64)
    loop_attr = np.repeat(
        np.asarray(GATV2_SELF_LOOP_EDGE_ATTR, dtype=np.uint8)[None, :],
        num_nodes,
        axis=0,
    )
    edge_blocks.append(np.stack([loop_nodes, loop_nodes]))
    edge_attr_blocks.append(loop_attr)

    edge_index = np.concatenate(edge_blocks, axis=1)
    edge_attr = np.concatenate(edge_attr_blocks, axis=0)

    return (
        torch.from_numpy(edge_index).to(torch.int64),
        torch.from_numpy(edge_attr).to(torch.uint8),
    )


def build_single_graph(
    window_df: "pd.DataFrame",
    feature_cols: list[str],
    label_col: str = "label_group",
    scaler_params: dict[str, object] | None = None,
    host_scaler_params: dict[str, object] | None = None,
) -> "Data":
    """Ensambla un objeto ``Data`` de PyG desde una única ventana temporal.

    Combina ``build_bipartite_nodes`` y ``build_bipartite_edges`` aplicando el
    padding de features de host y todos los metadatos por grafo.
    """
    from torch_geometric.data import Data

    if len(window_df) == 0:
        raise ValueError("window_df vacío — no se puede construir un grafo con 0 flujos")

    nodes = build_bipartite_nodes(
        window_df,
        feature_cols,
        label_col,
        scaler_params=scaler_params,
        host_scaler_params=host_scaler_params,
    )
    x_host = nodes["x_host"]
    x_flow = nodes["x_flow"]
    ip_mapping = nodes["ip_mapping"]
    num_hosts = x_host.shape[0]
    num_flows = x_flow.shape[0]

    edge_index, edge_attr = build_bipartite_edges(
        window_df,
        ip_mapping,
        flow_offset=num_hosts,
    )

    # Padding de las features de host hasta la dimensión de las de flow.
    num_features = x_flow.shape[1]
    x_host_padded = torch.zeros(num_hosts, num_features, dtype=torch.float32)
    host_feature_dim = min(x_host.shape[1], num_features)
    x_host_padded[:, :host_feature_dim] = x_host[:, :host_feature_dim]
    x = torch.cat([x_host_padded, x_flow], dim=0)

    data = Data(
        x=x,
        y=nodes["y"],
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_type=nodes["node_type"],
        flow_mask=nodes["flow_mask"],
        flow_id=nodes["flow_id"],
    )

    if "Timestamp" in window_df.columns:
        data.timestamp_start = window_df["Timestamp"].min()
        data.timestamp_end = window_df["Timestamp"].max()
    data.num_hosts = num_hosts
    data.num_flows = num_flows
    data.num_host_features = host_feature_dim
    data.edge_attr_dim = edge_attr.shape[1]

    return data


class BipartiteGraphBuilder:
    """Ventaneo temporal y construcción del grafo bipartito en un único punto.

    Encapsula ``generate_windows`` y ``build_single_graph`` para convertir un
    DataFrame de flujos en una lista de objetos ``Data`` de PyG.
    """

    def __init__(
        self,
        window_seconds: int = WINDOW["size_seconds"],
        stride_seconds: int = WINDOW["stride_seconds"],
        min_flows: int = WINDOW["min_flows"],
        max_flows: int | None = WINDOW["max_flows"],
    ) -> None:
        self.window_seconds = window_seconds
        self.stride_seconds = stride_seconds
        self.min_flows = min_flows
        self.max_flows = max_flows

    def build_from_dataframe(
        self,
        df: "pd.DataFrame",
        feature_cols: list[str],
        label_col: str = "label_group",
        scaler_params: dict[str, object] | None = None,
        host_scaler_params: dict[str, object] | None = None,
    ) -> "list[Data]":
        """Lista de grafos bipartitos a partir de un DataFrame de flujos."""
        if (
            GRAPH_WINDOW_COLUMN in df.columns
            and self.window_seconds == WINDOW["size_seconds"]
            and self.stride_seconds == WINDOW["stride_seconds"]
        ):
            windows = group_canonical_windows(
                df,
                window_col=GRAPH_WINDOW_COLUMN,
                min_flows=self.min_flows,
                max_flows=self.max_flows,
            )
        else:
            windows = generate_windows(
                df,
                window_seconds=self.window_seconds,
                stride_seconds=self.stride_seconds,
                min_flows=self.min_flows,
                max_flows=self.max_flows,
            )

        graphs: list[Data] = []
        for i, window_df in enumerate(windows):
            graph = build_single_graph(
                window_df,
                feature_cols,
                label_col,
                scaler_params=scaler_params,
                host_scaler_params=host_scaler_params,
            )
            logger.info(
                "Ventana %d/%d: %d hosts, %d flujos, %d aristas",
                i + 1,
                len(windows),
                graph.num_hosts,
                graph.num_flows,
                graph.edge_index.shape[1],
            )
            graphs.append(graph)

        return graphs

def save_graph_metadata(
    output_dir: str | Path,
    window_seconds: int,
    stride_seconds: int,
    min_flows: int,
    max_flows: int | None,
    feature_cols: list[str],
    num_graphs: int,
    extra: dict | None = None,
    source_parquet: str | Path | None = None,
) -> Path:
    """Persiste metadata.json con la información de construcción de los grafos."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "format_version": GRAPH_METADATA_FORMAT_VERSION,
        "window_seconds": window_seconds,
        "stride_seconds": stride_seconds,
        "min_flows": min_flows,
        "max_flows": max_flows,
        "feature_cols": feature_cols,
        "num_features": len(feature_cols),
        "num_graphs": num_graphs,
        "edge_attr_storage_dtype": GRAPH_EDGE_ATTR_STORAGE_DTYPE,
        "precomputed_self_loops": True,
        "gatv2_self_loop_edge_attr": GATV2_SELF_LOOP_EDGE_ATTR,
    }
    if source_parquet is not None:
        parquet_path = Path(source_parquet)
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet no encontrado: {parquet_path}")
        stat = parquet_path.stat()
        relative_path: str | None = None
        try:
            relative_path = str(parquet_path.relative_to(PATHS["DATA_PROCESSED"]))
        except ValueError:
            relative_path = None

        fingerprint, row_count = fingerprint_parquet_metadata(parquet_path)
        metadata["source_parquet"] = {
            "filename": parquet_path.name,
            "relative_path": relative_path,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "row_count": row_count,
            "fingerprint": fingerprint,
        }
    if extra is not None:
        metadata.update(extra)

    out_path = output_dir / "metadata.json"
    with open(out_path, "w") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Metadata de grafos guardado en %s", out_path)
    return out_path
