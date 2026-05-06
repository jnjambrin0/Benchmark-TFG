"""TabularDataset, FastTensorDataLoader y create_dataloaders.

GraphDataset y create_graph_dataloaders completan el pipeline de grafos.
"""

import gc
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset

from src.config import (
    GATV2_SELF_LOOP_EDGE_ATTR,
    GRAPH_BATCH_SIZE,
    GRAPH_EDGE_ATTR_NAMES,
    GRAPH_EDGE_SEMANTICS,
    GRAPH_EDGE_ATTR_STORAGE_DTYPE,
    PATHS,
    SEED,
    TABULAR_BATCH_SIZE,
)
from src.data.graph_builder import (
    GRAPH_METADATA_FORMAT_VERSION,
    fingerprint_parquet_metadata,
)
from src.utils.reproducibility import build_torch_generator, seed_worker

logger = logging.getLogger(__name__)

TENSOR_CACHE_FORMAT_VERSION = 3

__all__ = [
    "TabularDataset",
    "FastTensorDataLoader",
    "create_dataloaders",
    "prepare_tensor_cache",
    "GraphBatchSpec",
    "GraphSampleStats",
    "GraphDataset",
    "GraphDatasetView",
    "move_graph_batch_to_device",
    "resolve_graph_batch_budget_metric",
    "resolve_graph_batch_spec",
    "resolve_graph_feature_dims",
    "create_graph_dataloaders",
]


def _coerce_graph_dim(
    value: object,
    *,
    input_dim: int,
    context: str,
) -> int:
    """Valida y devuelve como int la anchura de una feature de grafo."""
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"{context} debe ser escalar, recibido tensor shape {tuple(value.shape)}"
            )
        value = value.item()

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{context} debe ser entero, recibido {type(value).__name__}")

    dim = int(value)
    if dim < 1 or dim > input_dim:
        raise ValueError(
            f"{context} debe cumplir 1 <= valor <= {input_dim}, recibido {dim}"
        )
    return dim


def _torch_dtype_name(dtype: torch.dtype) -> str:
    """Nombre abreviado del dtype tal y como se serializa en el metadata."""
    return str(dtype).removeprefix("torch.")


GRAPH_BATCH_BUDGET_METRICS: tuple[str, ...] = ("num_edges", "num_nodes")


@dataclass(frozen=True)
class GraphSampleStats:
    """Estadísticos exactos de tamaño de un grafo serializado en ``.pt``."""

    num_nodes: int
    num_edges: int
    num_flows: int
    num_hosts: int
    serialized_bytes: int

    def budget(self, metric: str) -> int:
        """Valor de budget configurado para este grafo."""
        resolved_metric = resolve_graph_batch_budget_metric(metric)
        return int(getattr(self, resolved_metric))


def resolve_graph_batch_budget_metric(metric: str) -> str:
    """Valida y normaliza la métrica del budget de un batch de grafos."""
    resolved_metric = str(metric).strip().lower()
    if resolved_metric not in GRAPH_BATCH_BUDGET_METRICS:
        raise ValueError(
            "la métrica del budget debe ser una de "
            f"{GRAPH_BATCH_BUDGET_METRICS}, recibido {metric!r}"
        )
    return resolved_metric


@dataclass(frozen=True)
class GraphBatchSpec:
    """Contrato de batch (collate y traslado a device) específico por modelo."""

    name: str
    collate_keys: tuple[str, ...]
    device_keys: tuple[str, ...]
    cast_edge_attr_to_float32: bool = False
    runtime_metadata_keys: tuple[str, ...] = field(default_factory=tuple)


GATV2_GRAPH_BATCH_SPEC = GraphBatchSpec(
    name="gatv2",
    collate_keys=("x", "y", "edge_index", "edge_attr", "flow_mask"),
    device_keys=("x", "y", "edge_index", "edge_attr", "flow_mask", "batch"),
    cast_edge_attr_to_float32=True,
    runtime_metadata_keys=("precomputed_self_loops", "gatv2_self_loop_edge_attr"),
)

HAGNN_GRAPH_BATCH_SPEC = GraphBatchSpec(
    name="hagnn",
    collate_keys=("x", "y", "edge_index", "edge_attr", "flow_mask"),
    device_keys=("x", "y", "edge_index", "edge_attr", "flow_mask"),
    cast_edge_attr_to_float32=True,
    runtime_metadata_keys=("precomputed_self_loops",),
)


def resolve_graph_batch_spec(
    model_name: str | None = None,
    *,
    batch_spec: GraphBatchSpec | None = None,
) -> GraphBatchSpec | None:
    """Resuelve el GraphBatchSpec canónico para un runtime de entrenamiento."""
    if batch_spec is not None:
        return batch_spec
    if model_name is None:
        return None
    if model_name == "gatv2":
        return GATV2_GRAPH_BATCH_SPEC
    if model_name == "hagnn":
        return HAGNN_GRAPH_BATCH_SPEC
    raise ValueError(f"Modelo no soportado para graph batch spec: {model_name}")


def _graph_runtime_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Metadata mínima necesaria solo en runtime durante el forward del modelo."""
    if metadata is None:
        return {
            "precomputed_self_loops": False,
            "gatv2_self_loop_edge_attr": tuple(GATV2_SELF_LOOP_EDGE_ATTR),
        }

    gatv2_self_loop = metadata.get("gatv2_self_loop_edge_attr", GATV2_SELF_LOOP_EDGE_ATTR)
    if not isinstance(gatv2_self_loop, list) or len(gatv2_self_loop) != len(GRAPH_EDGE_ATTR_NAMES):
        raise ValueError(
            "graph metadata gatv2_self_loop_edge_attr debe ser una lista de "
            f"{len(GRAPH_EDGE_ATTR_NAMES)} valores"
        )

    return {
        "precomputed_self_loops": bool(metadata.get("precomputed_self_loops", False)),
        "gatv2_self_loop_edge_attr": tuple(int(value) for value in gatv2_self_loop),
    }


class GraphDatasetView(Dataset):
    """Vista perezosa del dataset que expone solo los tensores necesarios en runtime."""

    def __init__(self, dataset: "GraphDataset", batch_spec: GraphBatchSpec) -> None:
        self._dataset = dataset
        self.batch_spec = batch_spec
        self.metadata = dataset.metadata
        self.runtime_metadata = _graph_runtime_metadata(dataset.metadata)

    def __len__(self) -> int:
        return len(self._dataset)

    @property
    def size_proxies(self) -> list[int]:
        return self._dataset.size_proxies

    @property
    def graph_stats(self) -> list[GraphSampleStats]:
        return self._dataset.graph_stats

    @property
    def base_dataset(self) -> "GraphDataset":
        return self._dataset

    def graph_budget_values(self, metric: str) -> list[int]:
        return self._dataset.graph_budget_values(metric)

    def __getitem__(self, idx: int):
        from torch_geometric.data import Data

        data = self._dataset[idx]
        filtered = Data()
        for key in self.batch_spec.collate_keys:
            if not hasattr(data, key):
                raise KeyError(
                    f"GraphDatasetView no tiene la clave '{key}' requerida por {self.batch_spec.name}"
                )
            setattr(filtered, key, getattr(data, key))
        return filtered


def move_graph_batch_to_device(
    batch: Any,
    device: torch.device,
    batch_spec: GraphBatchSpec | None,
    *,
    runtime_metadata: dict[str, Any] | None = None,
):
    """Mueve a device solo los tensores requeridos y adjunta los flags de runtime."""
    if batch_spec is None:
        moved = batch.to(device)
    else:
        moved = batch.to(device, *batch_spec.device_keys)

    if batch_spec is not None and batch_spec.cast_edge_attr_to_float32:
        moved.edge_attr = moved.edge_attr.to(dtype=torch.float32)

    resolved_runtime_metadata = runtime_metadata or {}
    for key in (batch_spec.runtime_metadata_keys if batch_spec is not None else resolved_runtime_metadata.keys()):
        if key in resolved_runtime_metadata:
            setattr(moved, key, resolved_runtime_metadata[key])
    return moved


class _BudgetBucketBatchSampler(BatchSampler):
    """Agrupa índices de grafos de tamaño similar en batches deterministas con budget.

    En train mantenemos estocasticidad barajando los batches completos por epoch,
    mientras que la composición interna queda agrupada por tamaño para reducir la
    entropía de shapes que sufre el backend MPS.
    """

    def __init__(
        self,
        sample_costs: list[int],
        max_graphs_per_batch: int,
        *,
        budget_metric: str,
        batch_budget_limit: int | None,
        shuffle_batches: bool,
        seed: int,
    ) -> None:
        if max_graphs_per_batch < 1:
            raise ValueError(
                f"max_graphs_per_batch debe ser >= 1, recibido {max_graphs_per_batch}"
            )
        if not sample_costs:
            raise ValueError("sample_costs no puede estar vacío")
        self.sample_costs = [int(cost) for cost in sample_costs]
        if any(cost < 1 for cost in self.sample_costs):
            raise ValueError("sample_costs solo puede contener enteros positivos")

        self.budget_metric = resolve_graph_batch_budget_metric(budget_metric)
        self.max_graphs_per_batch = int(max_graphs_per_batch)
        self.batch_budget_limit = (
            None if batch_budget_limit is None else int(batch_budget_limit)
        )
        if self.batch_budget_limit is not None and self.batch_budget_limit < 1:
            raise ValueError(
                "batch_budget_limit debe ser >= 1 si se proporciona, recibido "
                f"{self.batch_budget_limit}"
            )

        sorted_indices = sorted(
            range(len(self.sample_costs)),
            key=lambda index: (self.sample_costs[index], index),
        )
        self._batches: list[list[int]] = []
        self.batch_costs: list[int] = []
        current_batch: list[int] = []
        current_cost = 0

        for index in sorted_indices:
            graph_cost = self.sample_costs[index]
            current_batch_full = len(current_batch) >= self.max_graphs_per_batch
            would_exceed_budget = (
                self.batch_budget_limit is not None
                and bool(current_batch)
                and current_cost + graph_cost > self.batch_budget_limit
            )
            if current_batch and (current_batch_full or would_exceed_budget):
                self._batches.append(current_batch)
                self.batch_costs.append(current_cost)
                current_batch = []
                current_cost = 0

            if (
                self.batch_budget_limit is not None
                and graph_cost > self.batch_budget_limit
            ):
                self._batches.append([index])
                self.batch_costs.append(graph_cost)
                continue

            current_batch.append(index)
            current_cost += graph_cost
            if len(current_batch) >= self.max_graphs_per_batch:
                self._batches.append(current_batch)
                self.batch_costs.append(current_cost)
                current_batch = []
                current_cost = 0

        if current_batch:
            self._batches.append(current_batch)
            self.batch_costs.append(current_cost)

        self.shuffle_batches = shuffle_batches
        self.seed = seed
        self._iteration = 0
        self.oversized_batch_count = sum(
            1
            for batch_cost in self.batch_costs
            if self.batch_budget_limit is not None
            and batch_cost > self.batch_budget_limit
        )

    def __iter__(self):
        batch_order = list(range(len(self._batches)))
        if self.shuffle_batches and len(batch_order) > 1:
            generator = build_torch_generator(self.seed + self._iteration)
            permuted = torch.randperm(len(batch_order), generator=generator).tolist()
            batch_order = [batch_order[index] for index in permuted]

        self._iteration += 1
        for batch_index in batch_order:
            yield self._batches[batch_index]

    def __len__(self) -> int:
        return len(self._batches)


def _cache_signature(feature_cols: list[str], label_col: str) -> str:
    """Hash determinista de feature_cols + label_col para detectar caché obsoleta."""
    content = json.dumps({"feature_cols": sorted(feature_cols), "label_col": label_col})
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def _fingerprint_file(path: Path) -> str | None:
    """Fingerprint corto del contenido del fichero, o None si no existe."""
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _describe_metadata_file(data_dir: Path) -> dict[str, Any]:
    """Describe metadata.json para invalidar la caché de tensores."""
    metadata_path = data_dir / "metadata.json"
    if not metadata_path.exists():
        return {
            "filename": "metadata.json",
            "exists": False,
            "fingerprint": None,
            "size_bytes": None,
            "mtime_ns": None,
        }

    stat = metadata_path.stat()
    return {
        "filename": metadata_path.name,
        "exists": True,
        "fingerprint": _fingerprint_file(metadata_path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _describe_parquet_file(parquet_path: Path) -> dict[str, Any]:
    """Describe un parquet de entrada para invalidar la caché de tensores."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet no encontrado: {parquet_path}")

    stat = parquet_path.stat()
    fingerprint, row_count = fingerprint_parquet_metadata(parquet_path)

    return {
        "filename": parquet_path.name,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "row_count": row_count,
        "fingerprint": fingerprint,
    }


def _build_tensor_cache_manifest(
    data_dir: Path,
    feature_cols: list[str],
    label_col: str,
    splits: tuple[str, ...],
) -> dict[str, Any]:
    """Construye el manifest de caché actual a partir de las entradas de data_dir."""
    split_manifest = {
        split: _describe_parquet_file(data_dir / f"{split}.parquet")
        for split in splits
    }
    return {
        "format_version": TENSOR_CACHE_FORMAT_VERSION,
        "signature": _cache_signature(feature_cols, label_col),
        "feature_cols": feature_cols,
        "label_col": label_col,
        "num_features": len(feature_cols),
        "metadata": _describe_metadata_file(data_dir),
        "splits": split_manifest,
    }


def _load_tensor_cache_manifest(data_dir: Path) -> dict[str, Any]:
    """Carga ``_tensor_cache.json`` desde disco."""
    cache_meta_path = data_dir / "_tensor_cache.json"
    if not cache_meta_path.exists():
        raise FileNotFoundError(f"Manifest de la caché de tensores no encontrado: {cache_meta_path}")
    with open(cache_meta_path) as f:
        return json.load(f)


def _validate_tensor_cache_manifest(
    cache_manifest: dict[str, Any],
    expected_manifest: dict[str, Any],
    splits: tuple[str, ...],
) -> None:
    """Compara el manifest de caché con las entradas actuales."""
    if cache_manifest.get("format_version") != TENSOR_CACHE_FORMAT_VERSION:
        raise ValueError(
            "Versión de formato de la caché de tensores incoherente: "
            f"{cache_manifest.get('format_version')} != {TENSOR_CACHE_FORMAT_VERSION}"
        )
    if cache_manifest.get("feature_cols") != expected_manifest["feature_cols"]:
        raise ValueError("feature_cols en la caché no coinciden con las entradas actuales")
    if cache_manifest.get("label_col") != expected_manifest["label_col"]:
        raise ValueError("label_col en la caché no coincide con las entradas actuales")
    if cache_manifest.get("num_features") != expected_manifest["num_features"]:
        raise ValueError("num_features en la caché no coincide con las entradas actuales")
    if cache_manifest.get("metadata") != expected_manifest["metadata"]:
        raise ValueError("Fingerprint del metadata de la caché obsoleto")

    manifest_splits = cache_manifest.get("splits")
    if not isinstance(manifest_splits, dict):
        raise ValueError("El manifest de la caché no tiene descriptores de split")

    for split in splits:
        cached_split = manifest_splits.get(split)
        if cached_split is None:
            raise ValueError(f"El manifest de la caché no contiene el split '{split}'")
        if cached_split != expected_manifest["splits"][split]:
            raise ValueError(f"El manifest de la caché para el split '{split}' está obsoleto")


def _validate_tensor_cache_files(
    data_dir: Path,
    feature_cols: list[str],
    expected_manifest: dict[str, Any],
    splits: tuple[str, ...],
) -> None:
    """Valida los ficheros de tensores cacheados contra el manifest esperado."""
    expected_num_features = len(feature_cols)
    for split in splits:
        features_path = data_dir / f"{split}_features.pt"
        labels_path = data_dir / f"{split}_labels.pt"

        if not features_path.exists() or not labels_path.exists():
            raise ValueError(f"Faltan ficheros de la caché para el split '{split}'")

        features = torch.load(features_path, mmap=True, weights_only=True)
        labels = torch.load(labels_path, mmap=True, weights_only=True)

        if features.ndim != 2:
            raise ValueError(
                f"features de la caché para '{split}' deben ser rank-2, "
                f"recibido shape {tuple(features.shape)}"
            )
        if labels.ndim != 1:
            raise ValueError(
                f"labels de la caché para '{split}' deben ser rank-1, "
                f"recibido shape {tuple(labels.shape)}"
            )
        if features.shape[1] != expected_num_features:
            raise ValueError(
                f"features de la caché para '{split}' tienen "
                f"{features.shape[1]} columnas, esperado {expected_num_features}"
            )
        if features.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Desajuste de filas en la caché para '{split}': "
                f"{features.shape[0]} filas de features vs {labels.shape[0]} labels"
            )

        expected_rows = expected_manifest["splits"][split]["row_count"]
        if features.shape[0] != expected_rows:
            raise ValueError(
                f"row_count de la caché incoherente para '{split}': "
                f"{features.shape[0]} filas cacheadas vs {expected_rows} en parquet"
            )

        del features, labels


def prepare_tensor_cache(
    data_dir: str | Path,
    feature_cols: list[str],
    label_col: str = "label_group",
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> None:
    """Pre-convierte los parquet a ficheros ``.pt`` contiguos para carga con mmap.

    Procesa un split cada vez para limitar el pico de RAM. Genera por split
    ``{split}_features.pt``, ``{split}_labels.pt`` y un ``_tensor_cache.json`` con
    firma de hash para detectar invalidación.
    """
    data_dir = Path(data_dir)
    expected_manifest = _build_tensor_cache_manifest(
        data_dir, feature_cols, label_col, splits,
    )
    sig = expected_manifest["signature"]

    cache_meta_path = data_dir / "_tensor_cache.json"
    if cache_meta_path.exists():
        try:
            existing = _load_tensor_cache_manifest(data_dir)
            _validate_tensor_cache_manifest(existing, expected_manifest, splits)
            _validate_tensor_cache_files(
                data_dir, feature_cols, expected_manifest, splits,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            logger.info("Caché de tensores invalidada: %s", exc)
        else:
            logger.info("Caché de tensores vigente (sig=%s); se omite", sig)
            return

    logger.info("Construyendo caché de tensores (sig=%s)…", sig)
    needed_cols = [*feature_cols, label_col]

    for split in splits:
        parquet_path = data_dir / f"{split}.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(f"Parquet no encontrado: {parquet_path}")

        # Validar el schema sin cargar el contenido del parquet.
        pf = pq.ParquetFile(parquet_path)
        schema_names = set(pf.schema_arrow.names)
        missing = set(needed_cols) - schema_names
        if missing:
            raise ValueError(f"Columnas ausentes en {parquet_path}: {sorted(missing)}")

        # Lectura row-group a row-group: limita pico de RAM a ~500 MB por chunk
        # en vez de ~68 GB del split completo cargado a la vez.
        n_rows = pf.metadata.num_rows
        n_feats = len(feature_cols)
        features = torch.empty(n_rows, n_feats, dtype=torch.float32)
        labels = torch.empty(n_rows, dtype=torch.long)

        offset = 0
        for rg_idx in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=needed_cols)
            chunk = table.to_pandas()
            n = len(chunk)

            features[offset:offset + n] = torch.from_numpy(
                chunk[feature_cols].to_numpy(dtype=np.float32),
            )
            labels[offset:offset + n] = torch.tensor(
                chunk[label_col].values, dtype=torch.long,
            )

            offset += n
            del chunk, table

        del pf
        gc.collect()

        torch.save(features, data_dir / f"{split}_features.pt")
        torch.save(labels, data_dir / f"{split}_labels.pt")

        logger.info(
            "Caché de tensores: %s — %d filas, %d features",
            split, len(labels), features.shape[1],
        )
        del features, labels
        gc.collect()

    with open(cache_meta_path, "w") as f:
        json.dump(expected_manifest, f, indent=2)
    logger.info("Caché de tensores completa (sig=%s)", sig)


class TabularDataset(Dataset):
    """Dataset tabular que carga un parquet en memoria como tensores.

    Si ``mmap=True`` se carga desde la caché de tensores con memory-mapping
    (requiere ``prepare_tensor_cache`` previamente).
    """

    def __init__(
        self,
        parquet_path: str | Path,
        feature_cols: list[str],
        label_col: str,
        *,
        mmap: bool = False,
    ) -> None:
        parquet_path = Path(parquet_path)
        if not feature_cols:
            raise ValueError("feature_cols no puede estar vacío")

        self._mmap = mmap
        self._target_device: torch.device | None = None

        if mmap:
            # Carga desde la caché de tensores precomputada con memory mapping.
            data_dir = parquet_path.parent
            split_name = parquet_path.stem  # p. ej. "train" desde "train.parquet"
            features_path = data_dir / f"{split_name}_features.pt"
            labels_path = data_dir / f"{split_name}_labels.pt"

            if not features_path.exists() or not labels_path.exists():
                raise FileNotFoundError(
                    f"Caché de tensores no encontrada para {split_name}. "
                    "Ejecuta antes prepare_tensor_cache()."
                )

            try:
                cache_manifest = _load_tensor_cache_manifest(data_dir)
                expected_manifest = _build_tensor_cache_manifest(
                    data_dir, feature_cols, label_col, (split_name,),
                )
                _validate_tensor_cache_manifest(
                    cache_manifest, expected_manifest, (split_name,),
                )
                _validate_tensor_cache_files(
                    data_dir, feature_cols, expected_manifest, (split_name,),
                )
            except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"La caché de tensores de {split_name} está obsoleta o inconsistente: {exc}"
                ) from exc

            self.features = torch.load(
                features_path, mmap=True, weights_only=True,
            )
            self.labels = torch.load(
                labels_path, mmap=True, weights_only=True,
            )
            logger.info(
                "TabularDataset mmap: %d filas, %d features desde %s",
                len(self.labels), self.features.shape[1], split_name,
            )
        else:
            if not parquet_path.exists():
                raise FileNotFoundError(f"Parquet no encontrado: {parquet_path}")

            # Validar el schema antes de leer.
            needed_cols = [*feature_cols, label_col]
            schema_names = set(pq.read_schema(parquet_path).names)
            missing = set(needed_cols) - schema_names
            if missing:
                raise ValueError(f"Columnas ausentes en parquet: {sorted(missing)}")

            # Leer solo lo necesario evita cargar strings/metadata (~15 GB).
            df = pd.read_parquet(parquet_path, columns=needed_cols)

            # to_numpy(float32) evita el intermedio float64 (~20 GB en train).
            self.features = torch.from_numpy(
                df[feature_cols].to_numpy(dtype=np.float32),
            )
            self.labels = torch.tensor(df[label_col].values, dtype=torch.long)

            logger.info(
                "TabularDataset cargado: %d filas, %d features desde %s",
                len(self.labels),
                len(feature_cols),
                parquet_path.name,
            )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        idx = torch.tensor(indices, dtype=torch.long)
        return list(zip(self.features[idx], self.labels[idx]))

    def to(self, device: torch.device) -> "TabularDataset":
        """Mueve features y labels a device para zero-copy batching.

        En mmap se guarda solo el device objetivo para transferir por batch,
        en vez de mover el dataset entero (lo que anularía el mmap).
        """
        if self._mmap:
            self._target_device = device
        else:
            self.features = self.features.to(device)
            self.labels = self.labels.to(device)
        return self


class FastTensorDataLoader:
    """DataLoader alternativo para tensores ya en device (zero-copy).

    Evita el overhead de DataLoader (sampler, collate, worker) y las
    transferencias CPU→GPU por batch. Compatible por duck-typing.
    """

    def __init__(
        self,
        dataset: TabularDataset,
        batch_size: int,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self._iteration = 0

    def __iter__(self):
        n = len(self.dataset)
        features = self.dataset.features
        labels = self.dataset.labels
        device = getattr(self.dataset, "_target_device", None) if getattr(self.dataset, "_mmap", False) else None

        if self.shuffle:
            if self.seed is not None:
                generator = build_torch_generator(self.seed + self._iteration)
                indices = torch.randperm(n, generator=generator).to(features.device)
            else:
                indices = torch.randperm(n, device=features.device)
            self._iteration += 1
            for start in range(0, n, self.batch_size):
                idx = indices[start:start + self.batch_size]
                f_batch, l_batch = features[idx], labels[idx]
                if device is not None:
                    yield f_batch.to(device, non_blocking=True), l_batch.to(device, non_blocking=True)
                else:
                    yield f_batch, l_batch
        else:
            for start in range(0, n, self.batch_size):
                end = min(start + self.batch_size, n)
                f_batch, l_batch = features[start:end], labels[start:end]
                if device is not None:
                    yield f_batch.to(device, non_blocking=True), l_batch.to(device, non_blocking=True)
                else:
                    yield f_batch, l_batch

    def __len__(self) -> int:
        """Número de batches."""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size


def create_dataloaders(
    feature_cols: list[str] | None = None,
    label_col: str = "label_group",
    batch_size: int = TABULAR_BATCH_SIZE,
    num_workers: int = 0,
    data_dir: str | Path | None = None,
    device: torch.device | None = None,
    mmap: bool = False,
    seed: int = SEED,
) -> tuple:
    """Crea DataLoaders para train/val/test desde los parquet procesados.

    Si ``device`` se proporciona, se devuelven ``FastTensorDataLoader`` zero-copy;
    en caso contrario, ``DataLoader`` estándar. ``mmap=True`` requiere ``device``
    y precalcula la caché de tensores si está obsoleta.
    """
    if data_dir is None:
        data_dir = PATHS["DATA_PROCESSED"]
    data_dir = Path(data_dir)

    if feature_cols is None:
        metadata_path = data_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"No se encontró metadata.json en {data_dir} "
                "(necesario para leer feature_cols)"
            )
        with open(metadata_path) as f:
            metadata = json.load(f)
        feature_cols = metadata["feature_cols"]

    if mmap:
        prepare_tensor_cache(data_dir, feature_cols, label_col)

    splits = ("train", "val", "test")
    datasets = {}
    for split in splits:
        parquet_path = data_dir / f"{split}.parquet"
        datasets[split] = TabularDataset(
            parquet_path, feature_cols, label_col, mmap=mmap,
        )

    if device is not None:
        for ds in datasets.values():
            ds.to(device)

        train_loader = FastTensorDataLoader(
            datasets["train"], batch_size=batch_size, shuffle=True, seed=seed,
        )
        val_loader = FastTensorDataLoader(
            datasets["val"], batch_size=batch_size, shuffle=False, seed=seed + 1,
        )
        test_loader = FastTensorDataLoader(
            datasets["test"], batch_size=batch_size, shuffle=False, seed=seed + 2,
        )
        logger.info(
            "FastTensorDataLoader on %s (mmap=%s): train=%d, val=%d, test=%d (batch_size=%d)",
            device, mmap,
            len(datasets["train"]),
            len(datasets["val"]),
            len(datasets["test"]),
            batch_size,
        )
        return train_loader, val_loader, test_loader

    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=build_torch_generator(seed),
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=build_torch_generator(seed + 1),
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=build_torch_generator(seed + 2),
    )

    logger.info(
        "DataLoaders creados: train=%d, val=%d, test=%d (batch_size=%d)",
        len(datasets["train"]),
        len(datasets["val"]),
        len(datasets["test"]),
        batch_size,
    )

    return train_loader, val_loader, test_loader


# ── Dataset y dataloaders de grafos (fase 3) ──────────────────────────────

class GraphDataset(Dataset):
    """Dataset perezoso de grafos PyG serializados.

    Indexa los ficheros ``.pt`` ordenados al inicializar y carga grafos a
    demanda en ``__getitem__``, evitando cargar todos en RAM (~6,4 GB para 16K).
    """

    def __init__(
        self,
        directory: str | Path,
        prefix: str = "graph",
        *,
        processed_root: str | Path | None = None,
    ) -> None:
        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directorio de grafos no encontrado: {directory}")

        self._directory = directory
        self._processed_root = (
            Path(processed_root) if processed_root is not None else None
        )
        self._files: list[Path] = sorted(directory.glob(f"{prefix}_*.pt"))
        if not self._files:
            raise ValueError(f"No se encontraron ficheros {prefix}_*.pt en {directory}")

        metadata_path = directory / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                self.metadata: dict | None = json.load(f)
            self._validate_graph_metadata(directory)
        else:
            self.metadata = None

        self._graph_stats = self._preload_graph_stats()
        self._size_proxies: list[int] = [
            stats.serialized_bytes for stats in self._graph_stats
        ]

        logger.info(
            "GraphDataset: %d grafos en %s (carga perezosa, stats preprocesadas)",
            len(self._files),
            directory,
        )

    def __len__(self) -> int:
        return len(self._files)

    @property
    def size_proxies(self) -> list[int]:
        """Devuelve los bytes serializados como proxy de tamaño por grafo."""
        return list(self._size_proxies)

    @property
    def graph_stats(self) -> list[GraphSampleStats]:
        """Estadísticos exactos por grafo extraídos del disco."""
        return list(self._graph_stats)

    def graph_budget_values(self, metric: str) -> list[int]:
        """Valor exacto de budget por grafo para la métrica indicada."""
        resolved_metric = resolve_graph_batch_budget_metric(metric)
        return [stats.budget(resolved_metric) for stats in self._graph_stats]

    def _coerce_optional_graph_stat(
        self,
        value: object,
        *,
        fallback: int,
        context: str,
    ) -> int:
        """Coacciona un stat opcional del grafo o usa el fallback seguro."""
        if value is None:
            return int(fallback)
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(
                    f"{context} debe ser escalar, recibido tensor shape {tuple(value.shape)}"
                )
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{context} debe ser entero, recibido {type(value).__name__}")
        resolved = int(value)
        if resolved < 0:
            raise ValueError(f"{context} debe ser >= 0, recibido {resolved}")
        return resolved

    def _extract_graph_stats(self, data: Any, *, file_path: Path) -> GraphSampleStats:
        """Extrae los stats exactos de tamaño de un grafo serializado."""
        num_nodes = int(data.x.shape[0])
        num_edges = int(data.edge_index.shape[1])
        flow_mask = getattr(data, "flow_mask", None)
        if flow_mask is None:
            raise ValueError(f"Grafo serializado sin flow_mask en {file_path}")
        if flow_mask.shape[0] != num_nodes:
            raise ValueError(
                f"Longitud de flow_mask incoherente en {file_path}: "
                f"{flow_mask.shape[0]} != {num_nodes}"
            )

        inferred_num_flows = int(flow_mask.sum().item())
        num_flows = self._coerce_optional_graph_stat(
            getattr(data, "num_flows", None),
            fallback=inferred_num_flows,
            context=f"num_flows del grafo serializado en {file_path}",
        )
        inferred_num_hosts = num_nodes - inferred_num_flows
        num_hosts = self._coerce_optional_graph_stat(
            getattr(data, "num_hosts", None),
            fallback=inferred_num_hosts,
            context=f"num_hosts del grafo serializado en {file_path}",
        )
        if num_flows + num_hosts != num_nodes:
            raise ValueError(
                f"Partición de nodos incoherente en {file_path}: "
                f"num_flows={num_flows}, num_hosts={num_hosts}, num_nodes={num_nodes}"
            )

        return GraphSampleStats(
            num_nodes=num_nodes,
            num_edges=num_edges,
            num_flows=num_flows,
            num_hosts=num_hosts,
            serialized_bytes=int(file_path.stat().st_size),
        )

    def _preload_graph_stats(self) -> list[GraphSampleStats]:
        """Pre-carga los stats exactos usados por el batching dinámico."""
        graph_stats: list[GraphSampleStats] = []
        for file_path in self._files:
            data = torch.load(file_path, weights_only=False)
            graph_stats.append(self._extract_graph_stats(data, file_path=file_path))
            del data
        return graph_stats

    def _resolve_source_parquet_path(self, directory: Path) -> Path:
        """Resuelve el parquet que originó este split de grafos."""
        if self.metadata is None:
            raise ValueError(f"Metadata del grafo ausente en {directory}")

        source_info = self.metadata.get("source_parquet")
        if not isinstance(source_info, dict):
            raise ValueError(f"source_parquet del metadata inválido en {directory}")

        filename = source_info.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"source_parquet sin filename en {directory}")

        relative_path = source_info.get("relative_path")
        if isinstance(relative_path, str) and relative_path:
            candidate_roots: list[Path] = []
            if self._processed_root is not None:
                candidate_roots.append(self._processed_root)
            candidate_roots.append(PATHS["DATA_PROCESSED"])

            seen: set[Path] = set()
            for root in candidate_roots:
                if root in seen:
                    continue
                seen.add(root)
                candidate = root / relative_path
                if candidate.exists():
                    return candidate

            preferred_root = (
                self._processed_root if self._processed_root is not None
                else PATHS["DATA_PROCESSED"]
            )
            return preferred_root / relative_path

        if self._processed_root is not None:
            matches = sorted(self._processed_root.rglob(filename))
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ValueError(
                    f"source_parquet ambiguo para {directory} bajo "
                    f"{self._processed_root}: {len(matches)} coincidencias para {filename}. "
                    "Regenera la fase 3 o usa un processed_root más concreto."
                )

        raise ValueError(
            f"source_parquet no resoluble para {directory}. "
            "Regenera la fase 3 o pasa processed_root."
        )

    def _validate_source_parquet(self, directory: Path) -> None:
        """Comprueba que el parquet fuente coincida con el metadata."""
        if self.metadata is None:
            return

        source_info = self.metadata.get("source_parquet")
        if source_info is None:
            return
        if not isinstance(source_info, dict):
            raise ValueError(f"source_parquet del metadata inválido en {directory}")

        parquet_path = self._resolve_source_parquet_path(directory)
        if not parquet_path.exists():
            raise ValueError(
                f"Dataset de grafos obsoleto en {directory}: parquet fuente no encontrado "
                f"en {parquet_path}. Regenera la fase 3 o pasa processed_root."
            )

        fingerprint, row_count = fingerprint_parquet_metadata(parquet_path)
        stat = parquet_path.stat()
        expected = {
            "filename": parquet_path.name,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "row_count": row_count,
            "fingerprint": fingerprint,
        }
        for key, actual_value in expected.items():
            expected_value = source_info.get(key)
            if expected_value != actual_value:
                raise ValueError(
                    f"Dataset de grafos obsoleto en {directory}: source_parquet {key} "
                    f"discrepa (metadata={expected_value}, actual={actual_value}). "
                    "Regenera la fase 3 o pasa el processed_root correcto."
                )

    def _validate_graph_metadata(self, directory: Path) -> None:
        """Compara metadata.json con los grafos en disco."""
        if self.metadata is None:
            return

        format_version = self.metadata.get("format_version")
        if format_version != GRAPH_METADATA_FORMAT_VERSION:
            raise ValueError(
                f"format_version del metadata incoherente en {directory}: "
                f"metadata={format_version}, esperado={GRAPH_METADATA_FORMAT_VERSION}"
            )

        expected_graphs = self.metadata.get("num_graphs")
        if expected_graphs != len(self._files):
            raise ValueError(
                f"num_graphs del metadata incoherente en {directory}: "
                f"metadata={expected_graphs}, ficheros={len(self._files)}"
            )

        feature_cols = self.metadata.get("feature_cols")
        num_features = self.metadata.get("num_features")
        if not isinstance(feature_cols, list):
            raise ValueError(f"Metadata sin feature_cols en {directory}")
        if num_features != len(feature_cols):
            raise ValueError(
                f"num_features incoherente en {directory}: "
                f"metadata={num_features}, len(feature_cols)={len(feature_cols)}"
            )

        first_graph = torch.load(self._files[0], weights_only=False)
        actual_num_features = first_graph.x.shape[1]
        if actual_num_features != num_features:
            raise ValueError(
                f"num_features del metadata difiere de los grafos en {directory}: "
                f"metadata={num_features}, graph.x.shape[1]={actual_num_features}"
            )

        edge_attr = getattr(first_graph, "edge_attr", None)
        if edge_attr is None:
            raise ValueError(f"Grafos serializados sin edge_attr en {directory}")
        if edge_attr.ndim != 2:
            raise ValueError(
                f"edge_attr serializado debe ser rank-2 en {directory}, "
                f"recibido shape {tuple(edge_attr.shape)}"
            )
        if edge_attr.shape[0] != first_graph.edge_index.shape[1]:
            raise ValueError(
                f"Filas de edge_attr incoherentes en {directory}: "
                f"edge_attr={edge_attr.shape[0]}, edge_index={first_graph.edge_index.shape[1]}"
            )
        metadata_edge_attr_storage_dtype = self.metadata.get("edge_attr_storage_dtype")
        if metadata_edge_attr_storage_dtype != GRAPH_EDGE_ATTR_STORAGE_DTYPE:
            raise ValueError(
                f"edge_attr_storage_dtype del metadata incoherente en {directory}: "
                f"metadata={metadata_edge_attr_storage_dtype}, "
                f"esperado={GRAPH_EDGE_ATTR_STORAGE_DTYPE}"
            )
        serialized_edge_attr_dtype = _torch_dtype_name(edge_attr.dtype)
        if serialized_edge_attr_dtype != GRAPH_EDGE_ATTR_STORAGE_DTYPE:
            raise ValueError(
                f"dtype de edge_attr serializado incoherente en {directory}: "
                f"graph={serialized_edge_attr_dtype}, esperado={GRAPH_EDGE_ATTR_STORAGE_DTYPE}"
            )

        metadata_edge_attr_dim = self.metadata.get("edge_attr_dim")
        if (
            isinstance(metadata_edge_attr_dim, bool)
            or not isinstance(metadata_edge_attr_dim, (int, np.integer))
            or int(metadata_edge_attr_dim) < 1
        ):
            raise ValueError(
                f"Metadata sin edge_attr_dim válido en {directory}"
            )
        validated_edge_attr_dim = int(metadata_edge_attr_dim)
        if edge_attr.shape[1] != validated_edge_attr_dim:
            raise ValueError(
                f"edge_attr_dim del metadata difiere de los grafos en {directory}: "
                f"metadata={validated_edge_attr_dim}, graph={edge_attr.shape[1]}"
            )

        metadata_edge_attr_names = self.metadata.get("edge_attr_names")
        if metadata_edge_attr_names != GRAPH_EDGE_ATTR_NAMES:
            raise ValueError(
                f"edge_attr_names del metadata incoherente en {directory}: "
                f"metadata={metadata_edge_attr_names}, esperado={GRAPH_EDGE_ATTR_NAMES}"
            )

        metadata_edge_semantics = self.metadata.get("edge_semantics")
        if metadata_edge_semantics != GRAPH_EDGE_SEMANTICS:
            raise ValueError(
                f"edge_semantics del metadata incoherente en {directory}: "
                f"metadata={metadata_edge_semantics}, esperado={GRAPH_EDGE_SEMANTICS}"
            )
        metadata_precomputed_self_loops = self.metadata.get("precomputed_self_loops")
        if metadata_precomputed_self_loops is not True:
            raise ValueError(
                f"precomputed_self_loops del metadata debe ser true en {directory}"
            )
        metadata_self_loop_edge_attr = self.metadata.get("gatv2_self_loop_edge_attr")
        if (
            not isinstance(metadata_self_loop_edge_attr, list)
            or len(metadata_self_loop_edge_attr) != validated_edge_attr_dim
        ):
            raise ValueError(
                f"gatv2_self_loop_edge_attr del metadata inválido en {directory}"
            )
        self_loop_mask = first_graph.edge_index[0] == first_graph.edge_index[1]
        if int(self_loop_mask.sum().item()) != int(first_graph.x.shape[0]):
            raise ValueError(
                f"Los grafos serializados deben mantener un self-loop por nodo en {directory}"
            )
        expected_self_loop_edge_attr = torch.tensor(
            metadata_self_loop_edge_attr,
            dtype=edge_attr.dtype,
        )
        if not torch.equal(
            edge_attr[self_loop_mask],
            expected_self_loop_edge_attr.repeat(first_graph.x.shape[0], 1),
        ):
            raise ValueError(
                f"edge_attr del self-loop incoherente en {directory}"
            )

        flow_id = getattr(first_graph, "flow_id", None)
        if flow_id is None:
            raise ValueError(f"Grafos serializados sin flow_id en {directory}")
        if flow_id.shape[0] != first_graph.x.shape[0]:
            raise ValueError(
                f"Longitud de flow_id incoherente en {directory}: "
                f"flow_id={flow_id.shape[0]}, nodos={first_graph.x.shape[0]}"
            )
        if flow_id[~first_graph.flow_mask].ne(-1).any():
            raise ValueError(
                f"Los flow_id de hosts deben ser -1 en {directory}"
            )
        if flow_id[first_graph.flow_mask].lt(0).any():
            raise ValueError(
                f"Los flow_id de los nodos flow deben ser no negativos en {directory}"
            )

        metadata_num_host_features = self.metadata.get("num_host_features")
        if metadata_num_host_features is None:
            raise ValueError(f"Metadata sin num_host_features en {directory}")
        validated_num_host_features = _coerce_graph_dim(
            metadata_num_host_features,
            input_dim=num_features,
            context=f"num_host_features del metadata en {directory}",
        )
        host_feature_names = self.metadata.get("host_feature_names")
        if not isinstance(host_feature_names, list):
            raise ValueError(
                f"Metadata sin host_feature_names en {directory}"
            )
        if len(host_feature_names) != validated_num_host_features:
            raise ValueError(
                f"Longitud de host_feature_names incoherente en {directory}: "
                f"metadata={len(host_feature_names)}, "
                f"num_host_features={validated_num_host_features}"
            )

        actual_num_host_features = getattr(first_graph, "num_host_features", None)
        if actual_num_host_features is None:
            raise ValueError(
                f"Grafos serializados sin num_host_features en {directory}"
            )
        validated_actual_num_host_features = _coerce_graph_dim(
            actual_num_host_features,
            input_dim=actual_num_features,
            context=f"num_host_features serializado en {directory}",
        )
        if validated_actual_num_host_features != validated_num_host_features:
            raise ValueError(
                f"num_host_features del metadata difiere de los grafos en {directory}: "
                f"metadata={validated_num_host_features}, "
                f"graph={validated_actual_num_host_features}"
            )

        self._validate_source_parquet(directory)

    def __getitem__(self, idx: int):
        data = torch.load(self._files[idx], weights_only=False)
        # MPS no soporta float64; convertimos por compatibilidad con grafos
        # serializados antes del fix float64→float32.
        for attr in ("timestamp_start", "timestamp_end"):
            val = getattr(data, attr, None)
            if val is not None and isinstance(val, torch.Tensor) and val.dtype == torch.float64:
                setattr(data, attr, val.float())
        return data


def resolve_graph_feature_dims(
    graph_dataset: "GraphDataset | GraphDatasetView",
) -> tuple[int, int]:
    """Resuelve las anchuras de flow y host del contrato de grafos.

    Prioriza el metadata (``num_features``, ``num_host_features``) y solo cae a
    ``x.shape[1]`` para ``num_features`` si no hay metadata. ``num_host_features``
    debe estar siempre en el metadata y en los grafos serializados.
    """
    base_dataset = getattr(graph_dataset, "base_dataset", graph_dataset)
    if graph_dataset.metadata and "num_features" in graph_dataset.metadata:
        input_dim = _coerce_graph_dim(
            graph_dataset.metadata["num_features"],
            input_dim=int(graph_dataset.metadata["num_features"]),
            context="Graph metadata num_features",
        )
    else:
        first_graph = base_dataset[0]
        input_dim = int(first_graph.x.shape[1])

    if not graph_dataset.metadata or "num_host_features" not in graph_dataset.metadata:
        raise ValueError(
            "Metadata sin num_host_features bajo el contrato oficial del benchmark"
        )
    host_feat_dim = _coerce_graph_dim(
        graph_dataset.metadata["num_host_features"],
        input_dim=input_dim,
        context="num_host_features del metadata",
    )
    return input_dim, host_feat_dim


def create_graph_dataloaders(
    batch_size: int = GRAPH_BATCH_SIZE,
    data_dir: str | Path | None = None,
    processed_root: str | Path | None = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    num_workers: int = 0,
    prefix: str = "graph",
    seed: int = SEED,
    model_name: str | None = None,
    batch_spec: GraphBatchSpec | None = None,
    batch_budget_limit: int | None = None,
    batch_budget_metric: str = "num_edges",
) -> tuple:
    """Crea los DataLoaders de PyG para los splits de grafos."""
    from torch_geometric.loader import DataLoader as PyGDataLoader

    if data_dir is None:
        data_dir = PATHS["DATA_GRAPHS"]
    data_dir = Path(data_dir)
    resolved_batch_spec = resolve_graph_batch_spec(
        model_name=model_name,
        batch_spec=batch_spec,
    )
    resolved_budget_metric = resolve_graph_batch_budget_metric(batch_budget_metric)

    loaders = []
    for split in splits:
        base_dataset = GraphDataset(
            data_dir / split,
            prefix=prefix,
            processed_root=processed_root,
        )
        ds: GraphDataset | GraphDatasetView
        if resolved_batch_spec is None:
            ds = base_dataset
        else:
            ds = GraphDatasetView(base_dataset, resolved_batch_spec)
        batch_sampler = _BudgetBucketBatchSampler(
            ds.graph_budget_values(resolved_budget_metric),
            max_graphs_per_batch=batch_size,
            budget_metric=resolved_budget_metric,
            batch_budget_limit=batch_budget_limit,
            shuffle_batches=(split == "train"),
            seed=seed if split == "train" else seed + len(loaders) + 1,
        )
        loader = PyGDataLoader(
            ds,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        )
        loader.batch_budget_metric = resolved_budget_metric
        loader.batch_budget_limit = batch_budget_limit
        loaders.append(loader)

    return tuple(loaders)
