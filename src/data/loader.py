"""Carga de CSVs del dataset CSE-CIC-IDS2018 improved (CNS2022)."""

import csv
import logging
import re
from datetime import date
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "detect_separator",
    "extract_date_from_filename",
    "load_single_csv",
]

_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


def detect_separator(path: Path, sample_bytes: int = 16384) -> str:
    """Detecta el separador de un fichero CSV leyendo los primeros bytes."""
    with open(path, newline="") as f:
        sample = f.read(sample_bytes)
    return csv.Sniffer().sniff(sample, delimiters=",;").delimiter


def extract_date_from_filename(filename: str) -> date:
    """Extrae la fecha DD-MM-YYYY embebida en el nombre de fichero."""
    match = re.search(r"(\d{2})-(\d{2})-(\d{4})", filename)
    if not match:
        raise ValueError(f"No se encontró fecha DD-MM-YYYY en '{filename}'")
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    return date(year, month, day)


def load_single_csv(path: str | Path) -> pd.DataFrame:
    """Carga un CSV del dataset y parsea timestamps.

    Args:
        path: Ruta al fichero CSV.

    Returns:
        DataFrame con columnas limpias y Timestamp como datetime64.

    Raises:
        FileNotFoundError: Si el fichero no existe.
        ValueError: Si el fichero no es un fichero regular o está vacío.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe: {path}")
    if not path.is_file():
        raise ValueError(f"No es un fichero: {path}")

    separator = detect_separator(path)
    df = pd.read_csv(path, sep=separator, engine="c")
    df.columns = df.columns.str.strip()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format=_TIMESTAMP_FORMAT)

    if len(df) == 0:
        raise ValueError(f"Fichero vacío: {path}")

    logger.info("Cargado %s | sep='%s' | %d filas", path.name, separator, len(df))
    return df
