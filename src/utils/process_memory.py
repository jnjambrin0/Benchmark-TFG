"""Diagnóstico de memoria a nivel de proceso (RSS/USS/footprint)."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
import re
import subprocess

import psutil

__all__ = [
    "ProcessMemorySnapshot",
    "capture_process_memory_snapshot",
    "format_process_memory_snapshot",
]


@dataclass(frozen=True, slots=True)
class ProcessMemorySnapshot:
    """Snapshot mínimo del consumo de memoria del proceso actual."""

    rss_bytes: int
    uss_bytes: int
    phys_footprint_bytes: int | None = None
    phys_footprint_peak_bytes: int | None = None


def _format_bytes(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _parse_footprint_value(output: str, field_name: str) -> int | None:
    """Parsea un campo del comando macOS ``footprint``."""
    pattern = rf"{field_name}:\s+([0-9.]+)\s+(KB|MB|GB)"
    match = re.search(pattern, output)
    if match is None:
        return None

    value = float(match.group(1))
    unit = match.group(2)
    scale = {
        "KB": 1024,
        "MB": 1024 ** 2,
        "GB": 1024 ** 3,
    }[unit]
    return int(value * scale)


def _capture_phys_footprint(pid: int) -> tuple[int | None, int | None]:
    """Contadores de phys_footprint de macOS si están disponibles."""
    if platform.system() != "Darwin":
        return None, None

    footprint_binary = "/usr/bin/footprint"
    if not os.path.exists(footprint_binary):
        return None, None

    try:
        output = subprocess.check_output(
            [footprint_binary, str(pid)],
            text=True,
            stderr=subprocess.STDOUT,
        )
    except Exception:
        return None, None

    return (
        _parse_footprint_value(output, "phys_footprint"),
        _parse_footprint_value(output, "phys_footprint_peak"),
    )


def capture_process_memory_snapshot(
    pid: int | None = None,
) -> ProcessMemorySnapshot:
    """Captura RSS/USS y, en macOS, phys_footprint del proceso indicado."""
    resolved_pid = os.getpid() if pid is None else int(pid)
    process = psutil.Process(resolved_pid)
    rss_bytes = int(process.memory_info().rss)
    try:
        uss_bytes = int(process.memory_full_info().uss)
    except Exception:
        uss_bytes = rss_bytes
    phys_footprint_bytes, phys_footprint_peak_bytes = _capture_phys_footprint(
        resolved_pid
    )
    return ProcessMemorySnapshot(
        rss_bytes=rss_bytes,
        uss_bytes=uss_bytes,
        phys_footprint_bytes=phys_footprint_bytes,
        phys_footprint_peak_bytes=phys_footprint_peak_bytes,
    )


def format_process_memory_snapshot(snapshot: ProcessMemorySnapshot) -> str:
    """Formatea un snapshot de memoria para los logs de entrenamiento."""
    parts = [
        f"rss={_format_bytes(snapshot.rss_bytes)}",
        f"uss={_format_bytes(snapshot.uss_bytes)}",
    ]
    if snapshot.phys_footprint_bytes is not None:
        parts.append(
            f"phys_footprint={_format_bytes(snapshot.phys_footprint_bytes)}"
        )
    if snapshot.phys_footprint_peak_bytes is not None:
        parts.append(
            "phys_footprint_peak="
            f"{_format_bytes(snapshot.phys_footprint_peak_bytes)}"
        )
    return " ".join(parts)
