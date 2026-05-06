"""Diagnóstico y guardrails de memoria del backend MPS."""

from __future__ import annotations

from dataclasses import dataclass
import logging

import torch

__all__ = [
    "MPSMemorySnapshot",
    "apply_mps_memory_guardrail",
    "capture_mps_memory_snapshot",
    "format_mps_memory_snapshot",
    "validate_mps_memory_fraction",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MPSMemorySnapshot:
    """Snapshot mínimo del estado del allocator MPS."""

    current_allocated_memory: int
    driver_allocated_memory: int
    recommended_max_memory: int


def _mps_apis_available() -> bool:
    if not hasattr(torch, "mps") or not hasattr(torch.backends, "mps"):
        return False
    if not torch.backends.mps.is_available():
        return False
    return all(
        hasattr(torch.mps, name)
        for name in (
            "current_allocated_memory",
            "driver_allocated_memory",
            "recommended_max_memory",
        )
    )


def _format_bytes(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def validate_mps_memory_fraction(fraction: float) -> float:
    """Valida que la fracción del guardrail MPS esté en (0, 1]."""
    resolved = float(fraction)
    if resolved <= 0.0 or resolved > 1.0:
        raise ValueError(
            "mps_memory_fraction debe estar en (0, 1] para el flujo oficial, "
            f"recibido {resolved}"
        )
    return resolved


def capture_mps_memory_snapshot(
    device: torch.device | None = None,
) -> MPSMemorySnapshot | None:
    """Snapshot del allocator MPS si el backend está activo."""
    if device is not None and device.type != "mps":
        return None
    if not _mps_apis_available():
        return None

    try:
        return MPSMemorySnapshot(
            current_allocated_memory=int(torch.mps.current_allocated_memory()),
            driver_allocated_memory=int(torch.mps.driver_allocated_memory()),
            recommended_max_memory=int(torch.mps.recommended_max_memory()),
        )
    except RuntimeError:
        return None


def format_mps_memory_snapshot(snapshot: MPSMemorySnapshot) -> str:
    """Formatea un snapshot MPS para los logs de entrenamiento."""
    recommended = snapshot.recommended_max_memory
    current_ratio = (
        snapshot.current_allocated_memory / recommended if recommended > 0 else 0.0
    )
    driver_ratio = (
        snapshot.driver_allocated_memory / recommended if recommended > 0 else 0.0
    )
    return (
        "current_allocated_memory=%s (%.1f%%) driver_allocated_memory=%s (%.1f%%) "
        "recommended_max_memory=%s"
        % (
            _format_bytes(snapshot.current_allocated_memory),
            current_ratio * 100.0,
            _format_bytes(snapshot.driver_allocated_memory),
            driver_ratio * 100.0,
            _format_bytes(snapshot.recommended_max_memory),
        )
    )


def apply_mps_memory_guardrail(
    device: torch.device,
    fraction: float,
    *,
    log: logging.Logger | None = None,
) -> bool:
    """Aplica el guardrail oficial de memoria MPS por proceso."""
    resolved_fraction = validate_mps_memory_fraction(fraction)
    active_logger = log or logger

    if device.type != "mps":
        active_logger.info(
            "Se omite el guardrail MPS: device=%s no usa MPS",
            device,
        )
        return False

    if (
        not hasattr(torch, "mps")
        or not hasattr(torch.backends, "mps")
        or not torch.backends.mps.is_available()
        or not hasattr(torch.mps, "set_per_process_memory_fraction")
    ):
        active_logger.warning(
            "Guardrail MPS no disponible en este entorno; se continúa sin "
            "límite por proceso"
        )
        return False

    try:
        torch.mps.set_per_process_memory_fraction(resolved_fraction)
    except Exception as exc:
        active_logger.warning(
            "Fallo al aplicar el guardrail MPS (fraction=%.2f): %s: %s",
            resolved_fraction,
            type(exc).__name__,
            exc,
        )
        return False

    active_logger.info(
        "Guardrail MPS aplicado con fraction=%.2f",
        resolved_fraction,
    )
    return True
