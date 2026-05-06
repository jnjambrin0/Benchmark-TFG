"""Utilidades: device, reproducibilidad."""

from src.utils.device import (
    DeviceResolution,
    cpu_operation,
    get_device,
    normalize_device_policy,
    resolve_model_device,
)
from src.utils.model_stats import (
    build_capacity_audit,
    count_official_resmlp_trainable_parameters,
    count_trainable_parameters,
)
from src.utils.process_memory import (
    ProcessMemorySnapshot,
    capture_process_memory_snapshot,
    format_process_memory_snapshot,
)
from src.utils.reproducibility import (
    build_torch_generator,
    get_git_commit_hash,
    seed_worker,
    set_seed,
)

__all__ = [
    "DeviceResolution",
    "get_device",
    "normalize_device_policy",
    "resolve_model_device",
    "cpu_operation",
    "count_trainable_parameters",
    "count_official_resmlp_trainable_parameters",
    "build_capacity_audit",
    "ProcessMemorySnapshot",
    "capture_process_memory_snapshot",
    "format_process_memory_snapshot",
    "set_seed",
    "seed_worker",
    "build_torch_generator",
    "get_git_commit_hash",
]
