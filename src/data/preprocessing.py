"""Preprocessing: limpieza, target multiclase, split temporal y normalización."""

import logging
import math

import numpy as np
import pandas as pd

from src.config import (
    ATTACK_GROUP_NAMES,
    CORRELATION_THRESHOLD,
    E1_DAY_SPLIT,
    E1_INTRA_DAY,
    E1_VAL_RATIO,
    GRAPH_WINDOW_COLUMN,
    WINDOW_SIZE_SECONDS,
    SKEW_THRESHOLD,
)

logger = logging.getLogger(__name__)

__all__ = [
    "clean_data",
    "encode_attack_groups",
    "split_e1_day",
    "e1_hybrid_split",
    "apply_normalization",
    "init_feature_stats",
    "accumulate_feature_stats",
    "init_train_stats",
    "accumulate_train_stats",
    "compute_feature_selection",
    "compute_norm_params",
    "remove_inf_and_nan_rows",
    "attach_graph_window_start",
]


def attach_graph_window_start(
    day_df: pd.DataFrame,
    *,
    timestamp_col: str,
    window_seconds: int = WINDOW_SIZE_SECONDS,
    window_col: str = GRAPH_WINDOW_COLUMN,
) -> pd.DataFrame:
    """Añade la columna canónica de ventana usada por las rutas tabular y de grafos."""
    if timestamp_col not in day_df.columns:
        raise KeyError(f"Columna '{timestamp_col}' no encontrada en el DataFrame")

    df = day_df.copy()
    if len(df) == 0:
        df[window_col] = pd.Series(dtype="datetime64[ns]")
        return df

    timestamps = pd.to_datetime(df[timestamp_col])
    anchor = pd.Timestamp(timestamps.min())
    window_delta = pd.Timedelta(seconds=window_seconds)
    window_offsets = ((timestamps - anchor) // window_delta).astype(np.int64)
    df[window_col] = anchor + pd.to_timedelta(window_offsets * window_seconds, unit="s")
    return df


def _split_full_train_day_with_window_coverage(
    day_df: pd.DataFrame,
    *,
    val_ratio: float,
    timestamp_col: str,
    label_col: str = "label_group",
    window_col: str = GRAPH_WINDOW_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide un día completo de train usando ventanas canónicas enteras.

    La validación se selecciona en la misma unidad de 30 s que después
    consumirá la pipeline de grafos, evitando leakage train/val al mover filas
    sueltas dentro de ventanas que el grafo construye completas.
    """
    if len(day_df) == 0:
        return day_df.copy(), day_df.iloc[0:0].copy()

    if window_col not in day_df.columns:
        day_df = attach_graph_window_start(
            day_df,
            timestamp_col=timestamp_col,
            window_col=window_col,
        )

    sorted_df = day_df.sort_values([window_col, timestamp_col], ignore_index=True)
    if label_col not in sorted_df.columns:
        target_val_rows = math.ceil(len(sorted_df) * val_ratio)
        val_mask = np.zeros(len(sorted_df), dtype=bool)
        val_rows = 0
        for _, window_df in list(sorted_df.groupby(window_col, sort=True))[::-1]:
            if val_rows >= target_val_rows:
                break
            positions = window_df.index.to_numpy(dtype=np.int64)
            val_mask[positions] = True
            val_rows += positions.size
        return (
            sorted_df.loc[~val_mask].reset_index(drop=True),
            sorted_df.loc[val_mask].reset_index(drop=True),
        )

    labels = sorted_df[label_col].to_numpy(dtype=np.int64)
    num_classes = max(len(ATTACK_GROUP_NAMES), int(labels.max()) + 1 if len(labels) > 0 else 0)
    total_counts = np.bincount(labels, minlength=num_classes).astype(np.int64)
    target_val_rows = math.ceil(len(sorted_df) * val_ratio)
    class_targets = np.zeros_like(total_counts)
    for class_id, total_count in enumerate(total_counts.tolist()):
        if total_count <= 1:
            continue
        class_targets[class_id] = min(
            total_count - 1,
            max(1, math.ceil(total_count * val_ratio)),
        )

    window_records: list[dict[str, object]] = []
    for window_start, positions in sorted_df.groupby(window_col, sort=True).indices.items():
        window_positions = np.asarray(positions, dtype=np.int64)
        window_counts = np.bincount(labels[window_positions], minlength=num_classes).astype(np.int64)
        window_records.append(
            {
                "window_start": window_start,
                "positions": window_positions,
                "counts": window_counts,
                "num_rows": int(window_positions.size),
            }
        )

    remaining_counts = total_counts.copy()
    val_counts = np.zeros_like(total_counts)
    selected_windows: set[pd.Timestamp] = set()
    val_rows = 0

    def _can_move(window_counts: np.ndarray) -> bool:
        active_classes = np.flatnonzero(window_counts)
        if active_classes.size == 0:
            return True
        return bool(np.all((remaining_counts[active_classes] - window_counts[active_classes]) >= 1))

    def _move_window(record: dict[str, object]) -> None:
        nonlocal val_rows
        window_counts = record["counts"]  # type: ignore[assignment]
        remaining_counts[:] = remaining_counts - window_counts
        val_counts[:] = val_counts + window_counts
        selected_windows.add(record["window_start"])  # type: ignore[arg-type]
        val_rows += int(record["num_rows"])

    for record in reversed(window_records):
        if val_rows >= target_val_rows:
            break
        window_counts = record["counts"]  # type: ignore[assignment]
        if _can_move(window_counts):
            _move_window(record)

    while True:
        unmet_classes = np.flatnonzero(val_counts < class_targets)
        if unmet_classes.size == 0:
            break

        progress = False
        unmet_set = set(int(class_id) for class_id in unmet_classes.tolist())
        for record in reversed(window_records):
            window_start = record["window_start"]  # type: ignore[assignment]
            if window_start in selected_windows:
                continue
            window_counts = record["counts"]  # type: ignore[assignment]
            if not _can_move(window_counts):
                continue
            if any(window_counts[class_id] > 0 for class_id in unmet_set):
                _move_window(record)
                progress = True
                break
        if not progress:
            break

    val_mask = sorted_df[window_col].isin(selected_windows).to_numpy(dtype=bool)
    train_portion = sorted_df.loc[~val_mask].reset_index(drop=True)
    val_portion = sorted_df.loc[val_mask].reset_index(drop=True)
    return train_portion, val_portion


def _split_intra_day_with_window_boundaries(
    day_df: pd.DataFrame,
    *,
    train_end: pd.Timestamp,
    test_start: pd.Timestamp,
    timestamp_col: str,
    window_col: str = GRAPH_WINDOW_COLUMN,
    window_seconds: int = WINDOW_SIZE_SECONDS,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide un escenario intra-día asignando ventanas canónicas enteras a cada split."""
    if len(day_df) == 0:
        empty = day_df.iloc[0:0].copy()
        return empty, empty, empty

    if window_col not in day_df.columns:
        day_df = attach_graph_window_start(
            day_df,
            timestamp_col=timestamp_col,
            window_seconds=window_seconds,
            window_col=window_col,
        )

    sorted_df = day_df.sort_values([window_col, timestamp_col], ignore_index=True)
    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    window_delta = pd.Timedelta(seconds=window_seconds)

    for window_start, window_df in sorted_df.groupby(window_col, sort=True):
        window_end = pd.Timestamp(window_start) + window_delta
        if window_end <= train_end:
            train_parts.append(window_df)
        elif pd.Timestamp(window_start) >= test_start:
            test_parts.append(window_df)
        else:
            val_parts.append(window_df)

    def _concat(parts: list[pd.DataFrame]) -> pd.DataFrame:
        if not parts:
            return sorted_df.iloc[0:0].copy()
        return pd.concat(parts, ignore_index=True)

    return _concat(train_parts), _concat(val_parts), _concat(test_parts)


def remove_inf_and_nan_rows(
    df: pd.DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Reemplaza Inf por NaN y elimina las filas con NaN en ``feature_cols``."""
    n_before = len(df)
    df = df.copy()
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_cols)
    n_dropped = n_before - len(df)
    logger.info("Paso 1 — Inf/NaN: %d filas eliminadas (%d → %d)", n_dropped, n_before, len(df))

    if df[feature_cols].isna().sum().sum() != 0:
        raise ValueError("Quedan NaN tras limpieza")
    if np.isinf(df[feature_cols].to_numpy()).sum() != 0:
        raise ValueError("Quedan Inf tras limpieza")
    return df


def clean_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    correlation_threshold: float = CORRELATION_THRESHOLD,
) -> tuple[pd.DataFrame, dict]:
    """Pipeline de limpieza: Inf/NaN, features constantes y correlacionadas.

    Los pasos 2 y 3 usan ``compute_feature_selection`` —la misma lógica que el
    pipeline incremental— para que batch y streaming compartan implementación.
    """
    feature_cols = list(feature_cols)  # no modificar la lista original
    rows_before = len(df)
    features_before = len(feature_cols)
    logger.info("Limpieza: %d filas, %d features", rows_before, features_before)

    # Paso 1: Inf/NaN
    df = remove_inf_and_nan_rows(df, feature_cols)

    # Pasos 2 y 3: feature selection vía acumuladores (idéntica al streaming).
    if len(df) >= 2 and len(feature_cols) >= 1:
        stats = init_feature_stats(len(feature_cols))
        accumulate_feature_stats(stats, df[feature_cols].to_numpy(dtype=np.float64))
        surviving_cols, removed_constant, removed_correlated = compute_feature_selection(
            stats, feature_cols, threshold=correlation_threshold,
        )
    else:
        surviving_cols = list(feature_cols)
        removed_constant = []
        removed_correlated = []

    # Eliminar columnas que no sobrevivieron
    to_drop = set(feature_cols) - set(surviving_cols)
    if to_drop:
        df = df.drop(columns=list(to_drop))
    feature_cols = surviving_cols

    # Postcondiciones
    if len(df) >= 2 and len(feature_cols) > 0:
        remaining_stds = df[feature_cols].std()
        if not (remaining_stds > 0).all():
            raise ValueError(
                f"Quedan features con std=0: {remaining_stds[remaining_stds == 0].index.tolist()}"
            )
    if len(df) >= 2 and len(feature_cols) > 1:
        corr_check = df[feature_cols].corr().abs()
        np.fill_diagonal(corr_check.values, 0)
        max_r = corr_check.max().max()
        if max_r > correlation_threshold:
            raise ValueError(f"Queda par con |r|={max_r:.4f} > {correlation_threshold}")

    report = {
        "rows_before": rows_before,
        "rows_after": len(df),
        "rows_dropped": rows_before - len(df),
        "features_before": features_before,
        "features_after": len(feature_cols),
        "features_removed_constant": removed_constant,
        "features_removed_correlated": removed_correlated,
        "surviving_feature_cols": feature_cols,
    }

    logger.info(
        "Limpieza completa: %d→%d filas, %d→%d features",
        rows_before, report["rows_after"],
        features_before, report["features_after"],
    )
    return df, report


def encode_attack_groups(
    df: pd.DataFrame,
    label_col: str = "Label",
    label_to_group: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Crea ``label_group`` con la agrupación oficial de 7 clases.

    Si ``label_to_group`` es None, se usa ``config.LABEL_TO_GROUP``.
    """
    if label_col not in df.columns:
        raise KeyError(f"Columna '{label_col}' no encontrada en el DataFrame")

    if label_to_group is None:
        from src.config import LABEL_TO_GROUP
        label_to_group = LABEL_TO_GROUP

    df = df.copy()
    stripped = df[label_col].str.strip()

    unique_labels = set(stripped.unique())
    unmapped = unique_labels - set(label_to_group.keys())
    if unmapped:
        raise ValueError(
            f"Labels sin mapping en label_to_group: {sorted(unmapped)}"
        )

    df["label_group"] = stripped.map(label_to_group).astype(np.int8)

    group_counts = df["label_group"].value_counts().sort_index()
    for group_id, count in group_counts.items():
        from src.config import ATTACK_GROUP_NAMES

        group_name = ATTACK_GROUP_NAMES.get(int(group_id), "?")
        logger.info(
            "  Grupo %d (%s): %d (%.1f%%)",
            group_id,
            group_name,
            count,
            count / len(df) * 100 if len(df) > 0 else 0,
        )

    return df

def split_e1_day(
    day_df: pd.DataFrame,
    day_name: str,
    day_split: dict[str, dict] | None = None,
    intra_day: dict[str, dict[str, str]] | None = None,
    val_ratio: float = E1_VAL_RATIO,
    timestamp_col: str = "Timestamp",
    window_col: str = GRAPH_WINDOW_COLUMN,
) -> dict[str, pd.DataFrame]:
    """Divide un único día según la estrategia E1 híbrida.

    Devuelve un dict con las claves ``{"train", "val", "test"}`` que apliquen.
    """
    if day_split is None:
        day_split = E1_DAY_SPLIT
    if intra_day is None:
        intra_day = E1_INTRA_DAY

    if timestamp_col not in day_df.columns:
        raise KeyError(f"Columna '{timestamp_col}' no encontrada en el DataFrame")
    if day_name not in day_split:
        return {}

    config = day_split[day_name]
    day_df = day_df.sort_values(timestamp_col, ignore_index=True)
    if window_col not in day_df.columns:
        day_df = attach_graph_window_start(
            day_df,
            timestamp_col=timestamp_col,
            window_col=window_col,
        )
    target_split = config["split"]
    is_intra = config.get("intra_day", False)

    result: dict[str, pd.DataFrame] = {}

    if is_intra and day_name in intra_day:
        cutoffs = intra_day[day_name]
        first_ts = pd.Timestamp(day_df[timestamp_col].iloc[0])
        date_str = first_ts.strftime("%Y-%m-%d")

        train_end = pd.Timestamp(f"{date_str} {cutoffs['train_end']}")
        test_start = pd.Timestamp(f"{date_str} {cutoffs['test_start']}")
        train_portion, val_portion, test_portion = _split_intra_day_with_window_boundaries(
            day_df,
            train_end=train_end,
            test_start=test_start,
            timestamp_col=timestamp_col,
            window_col=window_col,
        )

        if len(train_portion) > 0:
            result["train"] = train_portion
        if len(val_portion) > 0:
            result["val"] = val_portion
        if len(test_portion) > 0:
            result["test"] = test_portion
        return result

    if target_split == "train":
        train_portion, val_portion = _split_full_train_day_with_window_coverage(
            day_df,
            val_ratio=val_ratio,
            timestamp_col=timestamp_col,
            window_col=window_col,
        )
        if len(train_portion) > 0:
            result["train"] = train_portion
        if len(val_portion) > 0:
            result["val"] = val_portion
        return result

    if target_split == "test":
        result["test"] = day_df
        return result

    if target_split == "val":
        result["val"] = day_df

    return result


def e1_hybrid_split(
    df: pd.DataFrame,
    day_split: dict[str, dict] | None = None,
    intra_day: dict[str, dict[str, str]] | None = None,
    val_ratio: float = E1_VAL_RATIO,
    timestamp_col: str = "Timestamp",
    day_col: str = "day",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split E1 híbrido: días completos más intra-día para BruteForce y Botnet.

    Días con ``intra_day=True``: cada ventana canónica completa va a train/val/test
    según el cutoff oficial; las que cruzan o caen en el gap entran enteras en val.
    Días completos de train: holdout coverage-aware sobre ventanas canónicas, de
    modo que el invariante temporal es por ventana y no por fila.
    """
    if day_split is None:
        day_split = E1_DAY_SPLIT
    if intra_day is None:
        intra_day = E1_INTRA_DAY

    if timestamp_col not in df.columns:
        raise KeyError(f"Columna '{timestamp_col}' no encontrada en el DataFrame")
    if day_col not in df.columns:
        raise KeyError(f"Columna '{day_col}' no encontrada en el DataFrame")

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for day_name in day_split:
        day_df = df[df[day_col] == day_name].copy()
        if len(day_df) == 0:
            continue

        day_portions = split_e1_day(
            day_df=day_df,
            day_name=day_name,
            day_split=day_split,
            intra_day=intra_day,
            val_ratio=val_ratio,
            timestamp_col=timestamp_col,
        )
        if "train" in day_portions:
            train_parts.append(day_portions["train"])
        if "val" in day_portions:
            val_parts.append(day_portions["val"])
        if "test" in day_portions:
            test_parts.append(day_portions["test"])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    val_df = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()

    total = len(df)
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        logger.info(
            "E1 hybrid split %s: %d filas (%.1f%%)",
            name, len(split_df),
            len(split_df) / total * 100 if total > 0 else 0,
        )

    if "label_group" in df.columns:
        for name, split_df in [("train", train_df), ("test", test_df)]:
            if len(split_df) > 0:
                categories = set(split_df["label_group"].unique())
                # La clase Benign (0) no cuenta para la cobertura de ataques.
                attack_categories = categories - {0}
                if len(attack_categories) < 6:
                    logger.warning(
                        "E1 %s tiene solo %d categorias de ataque (esperado 6): %s",
                        name, len(attack_categories), sorted(attack_categories),
                    )

    return train_df, val_df, test_df


def apply_normalization(
    df: pd.DataFrame,
    surviving_cols: list[str],
    log1p_cols: list[str],
    means: dict[str, float],
    stds: dict[str, float],
) -> pd.DataFrame:
    """Aplica log1p sign-preserving y estandarización (devuelve copia)."""
    df = df.copy()
    if len(df) == 0:
        return df

    if log1p_cols:
        for col in log1p_cols:
            if col in df.columns:
                vals = df[col]
                df[col] = np.log1p(np.abs(vals)) * np.sign(vals)

    # Means/stds se calculan en float64 y se aplican en float32 al normalizar.
    if surviving_cols:
        means_arr = np.array([means[c] for c in surviving_cols], dtype=np.float32)
        stds_arr = np.array([stds[c] for c in surviving_cols], dtype=np.float32)
        df[surviving_cols] = (
            df[surviving_cols].to_numpy(dtype=np.float32) - means_arr
        ) / stds_arr

    return df

def init_feature_stats(n_features: int) -> dict:
    """Acumuladores all-data (n, sums, sums_sq, cross) para std y correlación."""
    return {
        "n": 0,
        "sums": np.zeros(n_features, dtype=np.float64),
        "sums_sq": np.zeros(n_features, dtype=np.float64),
        "cross": np.zeros((n_features, n_features), dtype=np.float64),
    }


def accumulate_feature_stats(stats: dict, X: np.ndarray) -> None:
    """Acumula un chunk de datos en los acumuladores all-data (in-place)."""
    X = np.asarray(X, dtype=np.float64)
    stats["n"] += X.shape[0]
    stats["sums"] += X.sum(axis=0)
    stats["sums_sq"] += (X ** 2).sum(axis=0)
    stats["cross"] += X.T @ X


def init_train_stats(n_features: int) -> dict:
    """Acumuladores train (skew y norma log1p)."""
    return {
        "n": 0,
        "sums": np.zeros(n_features, dtype=np.float64),
        "sums_sq": np.zeros(n_features, dtype=np.float64),
        "sums_cube": np.zeros(n_features, dtype=np.float64),
        "log1p_sums": np.zeros(n_features, dtype=np.float64),
        "log1p_sums_sq": np.zeros(n_features, dtype=np.float64),
    }


def accumulate_train_stats(stats: dict, X: np.ndarray) -> None:
    """Acumula un chunk de datos en los acumuladores train (in-place)."""
    X = np.asarray(X, dtype=np.float64)
    stats["n"] += X.shape[0]
    stats["sums"] += X.sum(axis=0)
    stats["sums_sq"] += (X ** 2).sum(axis=0)
    stats["sums_cube"] += (X ** 3).sum(axis=0)
    log1p_X = np.log1p(np.abs(X)) * np.sign(X)
    stats["log1p_sums"] += log1p_X.sum(axis=0)
    stats["log1p_sums_sq"] += (log1p_X ** 2).sum(axis=0)


def compute_feature_selection(
    all_stats: dict,
    feature_cols: list[str],
    threshold: float = 0.95,
) -> tuple[list[str], list[str], list[tuple[str, str, float]]]:
    """Detecta features constantes y correlacionadas desde acumuladores incrementales."""
    n = all_stats["n"]
    if n < 2:
        logger.info("Feature selection: <2 filas, skip")
        return list(feature_cols), [], []

    sums = all_stats["sums"]
    sums_sq = all_stats["sums_sq"]
    cross = all_stats["cross"]

    # var = (Σx² - (Σx)²/n) / (n-1), ddof=1.
    var = (sums_sq - (sums ** 2) / n) / (n - 1)
    std = np.sqrt(np.maximum(var, 0.0))

    constant_mask = std == 0
    constant_dropped = [feature_cols[i] for i in range(len(feature_cols)) if constant_mask[i]]

    if constant_dropped:
        logger.info("Feature selection — constantes: eliminadas %d features %s",
                     len(constant_dropped), constant_dropped)
    else:
        logger.info("Feature selection — constantes: ninguna encontrada")

    surviving_idx = [i for i in range(len(feature_cols)) if not constant_mask[i]]
    if len(surviving_idx) < 2:
        surviving = [feature_cols[i] for i in surviving_idx]
        return surviving, constant_dropped, []

    # Correlación Pearson: cov(X,Y) = (Σxy - Σx·Σy/n)/(n-1); r = cov/(σx·σy).
    idx = np.array(surviving_idx)
    sub_cross = cross[np.ix_(idx, idx)]
    sub_sums = sums[idx]
    sub_std = std[idx]

    cov_matrix = (sub_cross - np.outer(sub_sums, sub_sums) / n) / (n - 1)
    std_outer = np.outer(sub_std, sub_std)
    # Tras eliminar constantes no debería haber div/0; protección por seguridad.
    std_outer = np.where(std_outer == 0, 1.0, std_outer)
    corr_matrix = np.abs(cov_matrix / std_outer)

    n_surv = len(surviving_idx)
    to_drop_local: set[int] = set()
    correlated_pairs: list[tuple[str, str, float]] = []

    for i in range(n_surv):
        if i in to_drop_local:
            continue
        for j in range(i + 1, n_surv):
            if j in to_drop_local:
                continue
            r = corr_matrix[i, j]
            if r > threshold:
                to_drop_local.add(j)
                kept_name = feature_cols[surviving_idx[i]]
                dropped_name = feature_cols[surviving_idx[j]]
                correlated_pairs.append((kept_name, dropped_name, round(float(r), 4)))

    if correlated_pairs:
        logger.info("Feature selection — correlación (>%.2f): eliminadas %d features, %d pares",
                     threshold, len(to_drop_local), len(correlated_pairs))
        for kept, dropped, r in correlated_pairs:
            logger.info("  |r|=%.4f: mantiene '%s', elimina '%s'", r, kept, dropped)
    else:
        logger.info("Feature selection — correlación: ningún par con |r| > %.2f", threshold)

    dropped_names = {feature_cols[surviving_idx[j]] for j in to_drop_local}
    surviving_cols = [feature_cols[i] for i in surviving_idx
                      if feature_cols[i] not in dropped_names]

    return surviving_cols, constant_dropped, correlated_pairs


def compute_norm_params(
    train_stats: dict,
    surviving_cols: list[str],
    accumulator_cols: list[str],
    skew_threshold: float = SKEW_THRESHOLD,
) -> tuple[list[str], dict[str, float], dict[str, float]]:
    """Parámetros de normalización (log1p_cols, medias y stds) desde acumuladores train."""
    missing = [c for c in surviving_cols if c not in set(accumulator_cols)]
    if missing:
        raise ValueError(
            f"surviving_cols contiene columnas no presentes en accumulator_cols: {missing}"
        )

    n = train_stats["n"]
    if not surviving_cols:
        return [], {}, {}

    col_to_idx = {c: i for i, c in enumerate(accumulator_cols)}
    idx = np.array([col_to_idx[c] for c in surviving_cols])

    if n == 0:
        means = {c: 0.0 for c in surviving_cols}
        stds = {c: 1.0 for c in surviving_cols}
        return [], means, stds

    sums = train_stats["sums"][idx]
    sums_sq = train_stats["sums_sq"][idx]
    mean_arr = sums / n

    if n < 2:
        # La media existe; std y skew requieren n >= 2.
        means_dict = {c: float(mean_arr[i]) for i, c in enumerate(surviving_cols)}
        stds_dict: dict[str, float] = {c: 1.0 for c in surviving_cols}
        logger.info("Normalización — log1p: 0 features (n=%d, skew no computable)", n)
        return [], means_dict, stds_dict

    var_arr = (sums_sq - (sums ** 2) / n) / (n - 1)

    # Skew de Fisher requiere n >= 3 (consistente con pandas .skew()).
    if n >= 3:
        sums_cube = train_stats["sums_cube"][idx]
        m2 = sums_sq / n - mean_arr ** 2
        m3 = sums_cube / n - 3 * mean_arr * sums_sq / n + 2 * mean_arr ** 3

        # Si m2=0 protegemos contra div/0.
        m2_safe = np.where(m2 > 0, m2, 1.0)
        skew_biased = m3 / (m2_safe ** 1.5)
        skew_biased = np.where(m2 > 0, skew_biased, 0.0)

        adjust = np.sqrt(n * (n - 1)) / (n - 2)
        skew = skew_biased * adjust

        log1p_cols = [surviving_cols[i] for i in range(len(surviving_cols))
                      if abs(skew[i]) > skew_threshold]
    else:
        log1p_cols = []

    logger.info("Normalización — log1p: %d features con |skew| > %.1f: %s",
                len(log1p_cols), skew_threshold, log1p_cols)

    # En features skewed normalizamos sobre la versión log1p.
    log1p_set = set(log1p_cols)
    log1p_sums = train_stats["log1p_sums"][idx]
    log1p_sums_sq = train_stats["log1p_sums_sq"][idx]

    means_dict = {}
    stds_dict = {}

    for i, col in enumerate(surviving_cols):
        if col in log1p_set:
            col_mean = log1p_sums[i] / n
            col_var = (log1p_sums_sq[i] - (log1p_sums[i] ** 2) / n) / (n - 1)
        else:
            col_mean = float(mean_arr[i])
            col_var = float(var_arr[i])

        col_std = float(np.sqrt(max(col_var, 0.0)))
        if col_std == 0.0 or np.isnan(col_std):
            col_std = 1.0
        means_dict[col] = float(col_mean)
        stds_dict[col] = col_std

    return log1p_cols, means_dict, stds_dict
