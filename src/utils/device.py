"""Política de dispositivo compartida por los runtimes oficiales."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Callable

import torch

from src.config import DEVICE_POLICY_CHOICES, OFFICIAL_DEVICE_POLICY_DEFAULTS

__all__ = [
    "DeviceResolution",
    "cpu_operation",
    "get_device",
    "normalize_device_policy",
    "resolve_model_device",
]

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"


@dataclass(frozen=True, slots=True)
class DeviceResolution:
    """Dispositivo resuelto junto con la política que lo seleccionó."""

    model_name: str
    requested_policy: str
    resolved_device: torch.device
    reason: str
    mps_available: bool
    pytorch_enable_mps_fallback: bool

    @property
    def device(self) -> torch.device:
        return self.resolved_device


def _mps_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )


def _mps_fallback_enabled() -> bool:
    return os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1"


def normalize_device_policy(policy: str | None, *, model_name: str) -> str:
    """Normaliza la política de dispositivo contra los defaults oficiales."""
    if model_name not in OFFICIAL_DEVICE_POLICY_DEFAULTS:
        raise ValueError(f"Modelo no soportado para device policy: {model_name}")

    resolved_policy = (
        OFFICIAL_DEVICE_POLICY_DEFAULTS[model_name]
        if policy is None
        else str(policy).strip().lower()
    )
    if resolved_policy not in DEVICE_POLICY_CHOICES:
        raise ValueError(
            "device policy debe ser uno de "
            f"{DEVICE_POLICY_CHOICES}, recibido {policy!r}"
        )
    return resolved_policy


def get_device() -> torch.device:
    """Mejor dispositivo acelerado disponible en este host."""
    if _mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_model_device(
    model_name: str,
    requested_policy: str | None = None,
) -> DeviceResolution:
    """Resuelve el device oficial para un runtime de modelo."""
    policy = normalize_device_policy(requested_policy, model_name=model_name)
    best_device = get_device()
    mps_available = bool(best_device.type == "mps" or _mps_available())
    pytorch_enable_mps_fallback = _mps_fallback_enabled()

    if policy == "cpu":
        return DeviceResolution(
            model_name=model_name,
            requested_policy=policy,
            resolved_device=torch.device("cpu"),
            reason="Política CPU explícita.",
            mps_available=mps_available,
            pytorch_enable_mps_fallback=pytorch_enable_mps_fallback,
        )

    if policy == "mps":
        if not _mps_available():
            raise ValueError(
                "La política 'mps' requiere torch.backends.mps.is_available()"
            )
        reason = "Política MPS explícita."
        if model_name == "gatv2":
            reason = (
                "Política MPS explícita. Ruta experimental/insegura en Apple "
                "Silicon: el forward de GATv2 puede crecer phys_footprint en MPS."
            )
        return DeviceResolution(
            model_name=model_name,
            requested_policy=policy,
            resolved_device=torch.device("mps"),
            reason=reason,
            mps_available=True,
            pytorch_enable_mps_fallback=pytorch_enable_mps_fallback,
        )

    if model_name in {"gatv2", "hagnn"} and best_device.type == "mps":
        if model_name == "gatv2":
            reason = (
                "Política auto oficial segura: GATv2 se mantiene en CPU cuando "
                "hay MPS porque el forward de PyG en MPS puede crecer phys_footprint."
            )
        else:
            reason = (
                "Política auto oficial segura: HAGNN se mantiene en CPU cuando "
                "hay MPS para evitar rebotes hiperbólicos CPU<->MPS."
            )
        return DeviceResolution(
            model_name=model_name,
            requested_policy=policy,
            resolved_device=torch.device("cpu"),
            reason=reason,
            mps_available=True,
            pytorch_enable_mps_fallback=pytorch_enable_mps_fallback,
        )

    if best_device.type == "mps":
        reason = "Política auto: mejor dispositivo acelerado disponible (MPS)."
    else:
        reason = "Política auto: cae a CPU porque MPS no está disponible."

    return DeviceResolution(
        model_name=model_name,
        requested_policy=policy,
        resolved_device=best_device,
        reason=reason,
        mps_available=mps_available,
        pytorch_enable_mps_fallback=pytorch_enable_mps_fallback,
    )


def _move_to(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, (tuple, list)):
        moved = [_move_to(item, device) for item in obj]
        return type(obj)(moved)
    return obj


def _iter_tensor_devices(obj: Any) -> list[torch.device]:
    if isinstance(obj, torch.Tensor):
        return [obj.device]
    if isinstance(obj, (tuple, list)):
        devices: list[torch.device] = []
        for item in obj:
            devices.extend(_iter_tensor_devices(item))
        return devices
    return []


def cpu_operation(fn: Callable, *args: Any, **kwargs: Any) -> Any:
    """Ejecuta ``fn`` en CPU y devuelve el resultado al device original."""
    tensor_devices: list[torch.device] = []
    for arg in args:
        tensor_devices.extend(_iter_tensor_devices(arg))
    for value in kwargs.values():
        tensor_devices.extend(_iter_tensor_devices(value))

    original_device = tensor_devices[0] if tensor_devices else torch.device("cpu")
    if all(device.type == "cpu" for device in tensor_devices):
        return fn(*args, **kwargs)

    cpu_args = [_move_to(arg, torch.device("cpu")) for arg in args]
    cpu_kwargs = {
        key: _move_to(value, torch.device("cpu"))
        for key, value in kwargs.items()
    }
    result = fn(*cpu_args, **cpu_kwargs)
    return _move_to(result, original_device)
