"""Identidad persistente de los flujos (flow_id)."""

from __future__ import annotations

import hashlib
from typing import Iterable

import numpy as np
import pandas as pd

from src.config import ALL_DAYS

__all__ = ["compose_flow_id", "fingerprint_flow_id_set", "fingerprint_flow_ids"]

_FLOW_ID_RAW_BITS = 56
_FLOW_ID_RAW_MAX = (1 << _FLOW_ID_RAW_BITS) - 1


def compose_flow_id(
    raw_ids: pd.Series | np.ndarray | Iterable[object],
    day_name: str,
) -> np.ndarray:
    """Genera flow_ids int64 deterministas a partir del ordinal del día y el id crudo."""
    if day_name not in ALL_DAYS:
        raise ValueError(f"day_name debe estar en ALL_DAYS, recibido {day_name!r}")

    raw_array = np.asarray(list(raw_ids) if not isinstance(raw_ids, (pd.Series, np.ndarray)) else raw_ids)
    if raw_array.ndim != 1:
        raise ValueError(f"raw_ids debe ser 1D, recibido shape {raw_array.shape}")
    if len(raw_array) == 0:
        return np.array([], dtype=np.int64)
    if raw_array.dtype.kind not in {"i", "u"}:
        raise ValueError("raw_ids debe ser de tipo entero")

    raw_ids_int64 = raw_array.astype(np.int64, copy=False)
    if (raw_ids_int64 < 0).any():
        raise ValueError("raw_ids debe ser no negativo")
    if (raw_ids_int64 > _FLOW_ID_RAW_MAX).any():
        raise ValueError(
            f"raw_ids debe ser <= {_FLOW_ID_RAW_MAX} para componer un flow_id persistente"
        )

    day_ordinal = ALL_DAYS.index(day_name)
    flow_ids = (np.int64(day_ordinal) << np.int64(_FLOW_ID_RAW_BITS)) | raw_ids_int64
    return flow_ids.astype(np.int64, copy=False)


def fingerprint_flow_ids(flow_ids: pd.Series | np.ndarray | Iterable[object]) -> str:
    """Fingerprint SHA256 determinista para una secuencia 1D de flow_ids."""
    flow_id_array = np.asarray(
        list(flow_ids) if not isinstance(flow_ids, (pd.Series, np.ndarray)) else flow_ids
    )
    if flow_id_array.ndim != 1:
        raise ValueError(f"flow_ids debe ser 1D, recibido shape {flow_id_array.shape}")

    int64_flow_ids = flow_id_array.astype(np.int64, copy=False)
    hasher = hashlib.sha256()
    hasher.update(int64_flow_ids.tobytes())
    return hasher.hexdigest()


def fingerprint_flow_id_set(flow_ids: pd.Series | np.ndarray | Iterable[object]) -> str:
    """Fingerprint SHA256 sobre el conjunto de flow_ids únicos."""
    flow_id_array = np.asarray(
        list(flow_ids) if not isinstance(flow_ids, (pd.Series, np.ndarray)) else flow_ids
    )
    if flow_id_array.ndim != 1:
        raise ValueError(f"flow_ids debe ser 1D, recibido shape {flow_id_array.shape}")

    unique_sorted_flow_ids = np.unique(flow_id_array.astype(np.int64, copy=False))
    hasher = hashlib.sha256()
    hasher.update(unique_sorted_flow_ids.tobytes())
    return hasher.hexdigest()
