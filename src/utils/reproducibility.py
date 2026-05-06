"""Utilidades de reproducibilidad."""

from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from src.config import PROJECT_ROOT

__all__ = ["set_seed", "seed_worker", "build_torch_generator", "get_git_commit_hash"]


def set_seed(seed: int) -> None:
    """Fija todas las seeds para reproducibilidad.

    No se activa ``torch.use_deterministic_algorithms(True)`` porque algunas
    operaciones no soportadas en MPS fallarían; MPS tampoco garantiza
    determinismo total.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Inicializa la seed de un worker del DataLoader desde la seed de torch."""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_torch_generator(seed: int) -> torch.Generator:
    """Genera un ``torch.Generator`` determinista con la seed dada."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def get_git_commit_hash(cwd: str | Path | None = None) -> str | None:
    """Hash del commit actual de git, o None si no se puede obtener."""
    repo_dir = Path(cwd) if cwd is not None else PROJECT_ROOT
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None

    if result.returncode != 0:
        return None

    commit_hash = result.stdout.strip()
    return commit_hash or None
