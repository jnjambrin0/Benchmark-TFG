"""Agrega los runs oficiales del benchmark y publica un resumen."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_SEEDS, NUM_CLASSES, PATHS
from src.utils.run_artifacts import (
    resolve_requested_seeds,
    validate_success_run_artifacts,
)

PRIMARY_METRIC = "macro_f1"
TIE_BREAKERS = ("weighted_f1", "balanced_accuracy", "accuracy")
ORDERED_MODELS = ("mlp", "gatv2", "hagnn")
COMMON_DATASET_SIGNATURE_KEYS = (
    "dataset_id",
    "dataset_version",
    "fit_split",
    "train_flow_id_fingerprint",
)

__all__ = ["compare_results", "main"]


def _parse_seed_dir_name(path: Path) -> int:
    """Extrae la seed entera de un nombre de directorio ``seed_<n>``."""
    prefix = "seed_"
    if not path.name.startswith(prefix):
        raise ValueError(f"Nombre de directorio de seed inválido: {path.name}")
    return int(path.name[len(prefix) :])


def _relative_path(path: Path, root: Path) -> str:
    """Path estable relativo al root de resultados."""
    return str(path.relative_to(root))


def _safe_metric(metrics: dict[str, Any], key: str) -> float:
    """Devuelve la métrica numérica de forma ordenable."""
    value = metrics.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    return float("-inf")


def _format_metric_with_std(metrics: dict[str, Any], key: str) -> str:
    """Formatea una métrica agregada con su desviación típica."""
    mean_value = metrics.get(key)
    if not isinstance(mean_value, (int, float)):
        return "-"
    std_value = metrics.get(f"{key}_std")
    if isinstance(std_value, (int, float)):
        return f"{float(mean_value):.4f} ± {float(std_value):.4f}"
    return f"{float(mean_value):.4f}"


def _canonical_signature(payload: dict[str, Any]) -> str:
    """Serialización determinista para comparaciones de igualdad."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _common_dataset_signature(dataset_signature: dict[str, Any]) -> dict[str, Any]:
    """Conserva solo los campos del dataset que deben coincidir entre modelos."""
    return {
        key: dataset_signature.get(key) for key in COMMON_DATASET_SIGNATURE_KEYS
    }


def _extract_best_epoch(run: dict[str, Any]) -> int | None:
    """Mejor epoch a partir de los artefactos de test validados."""
    best_epoch = run["split_artifacts"]["test"]["metrics"].get("best_epoch")
    if isinstance(best_epoch, int):
        return best_epoch
    metadata_best_epoch = run["metadata"].get("result_summary", {}).get("best_epoch")
    if isinstance(metadata_best_epoch, int):
        return metadata_best_epoch
    return None


def _extract_training_time_s(run: dict[str, Any]) -> float | None:
    """Duración de entrenamiento desde los artefactos de test validados."""
    training_time = run["split_artifacts"]["test"]["metrics"].get("training_time_s")
    if isinstance(training_time, (int, float)):
        return float(training_time)
    return None


def _build_run_entry(
    *,
    seed: int,
    run_dir: Path,
    results_dir: Path,
    validated: dict[str, Any],
) -> dict[str, Any]:
    """Entrada de resumen por seed."""
    split_artifacts = validated["split_artifacts"]
    return {
        "seed": seed,
        "run_dir": _relative_path(run_dir, results_dir),
        "metadata_path": _relative_path(run_dir / "metadata.json", results_dir),
        "metrics_path": _relative_path(run_dir / "metrics.json", results_dir),
        "f1_per_class_path": _relative_path(run_dir / "f1_per_class.json", results_dir),
        "confusion_matrix_path": _relative_path(run_dir / "confusion_matrix.npy", results_dir),
        "checkpoint_path": _relative_path(run_dir / "best.pt", results_dir),
        "val_metrics_path": _relative_path(run_dir / "val_metrics.json", results_dir),
        "test_metrics_path": _relative_path(run_dir / "test_metrics.json", results_dir),
        "best_epoch": _extract_best_epoch(validated),
        "training_time_s": _extract_training_time_s(validated),
        "metrics": validated["metrics"],
        "val_metrics": split_artifacts["val"]["metrics"],
        "test_metrics": split_artifacts["test"]["metrics"],
        "metadata": validated["metadata"],
    }


def _ensure_model_run_consistency(model_name: str, runs: list[dict[str, Any]]) -> None:
    """Exige que todas las seeds de un modelo compartan setup comparable."""
    benchmark_signatures = {
        _canonical_signature(run["metadata"]["benchmark"]) for run in runs
    }
    if len(benchmark_signatures) != 1:
        raise ValueError(f"Configuración de benchmark inconsistente entre seeds de {model_name}")

    dataset_signatures = {
        _canonical_signature(run["metadata"]["dataset_signature"]) for run in runs
    }
    if len(dataset_signatures) != 1:
        raise ValueError(f"dataset_signature inconsistente entre seeds de {model_name}")

    model_config_signatures = {
        _canonical_signature(run["metadata"]["model_config"]) for run in runs
    }
    if len(model_config_signatures) != 1:
        raise ValueError(f"model_config inconsistente entre seeds de {model_name}")


def _load_model_entry(
    *,
    model_name: str,
    results_dir: Path,
    requested_seeds: list[int],
) -> dict[str, Any]:
    """Carga y agrega todos los runs por seed solicitados para un modelo."""
    model_dir = results_dir / model_name
    if not model_dir.exists():
        raise ValueError(
            "El resumen oficial bajo "
            f"{results_dir} está incompleto: falta el directorio del modelo {model_name}."
        )

    runs: list[dict[str, Any]] = []
    missing_or_invalid_runs: list[dict[str, Any]] = []

    for seed in requested_seeds:
        run_dir = model_dir / f"seed_{seed}"
        if not run_dir.exists():
            missing_or_invalid_runs.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "run_dir": _relative_path(run_dir, results_dir),
                    "reason": "falta directorio del run",
                }
            )
            continue

        try:
            validated = validate_success_run_artifacts(
                run_dir,
                model_name=model_name,
                seed=seed,
                num_classes=NUM_CLASSES,
            )
        except (FileNotFoundError, ValueError) as exc:
            missing_or_invalid_runs.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "run_dir": _relative_path(run_dir, results_dir),
                    "reason": str(exc),
                }
            )
            continue

        runs.append(
            _build_run_entry(
                seed=seed,
                run_dir=run_dir,
                results_dir=results_dir,
                validated=validated,
            )
        )

    if missing_or_invalid_runs:
        details = "; ".join(
            f"{record['model']} seed {record['seed']} ({record['reason']})"
            for record in missing_or_invalid_runs
        )
        raise ValueError(
            "El resumen oficial bajo "
            f"{results_dir} está incompleto: {details}."
        )

    _ensure_model_run_consistency(model_name, runs)

    aggregated_metrics: dict[str, float] = {}
    for metric_name in (PRIMARY_METRIC, *TIE_BREAKERS):
        values = np.array(
            [_safe_metric(run["metrics"], metric_name) for run in runs],
            dtype=np.float64,
        )
        aggregated_metrics[metric_name] = float(values.mean())
        aggregated_metrics[f"{metric_name}_std"] = float(values.std(ddof=0))

    ordered_runs = sorted(
        runs,
        key=lambda run: (
            _safe_metric(run["metrics"], PRIMARY_METRIC),
            _safe_metric(run["metrics"], TIE_BREAKERS[0]),
            _safe_metric(run["metrics"], TIE_BREAKERS[1]),
            _safe_metric(run["metrics"], TIE_BREAKERS[2]),
            -run["seed"],
        ),
        reverse=True,
    )
    metadata = ordered_runs[0]["metadata"]

    return {
        "model": model_name,
        "metrics": aggregated_metrics,
        "requested_seeds": list(requested_seeds),
        "valid_seeds": [run["seed"] for run in runs],
        "best_seed": ordered_runs[0]["seed"],
        "worst_seed": ordered_runs[-1]["seed"],
        "run_count_requested": len(requested_seeds),
        "run_count_valid": len(runs),
        "runs": runs,
        "benchmark": metadata["benchmark"],
        "dataset_signature": metadata["dataset_signature"],
        "git_commit": metadata.get("git_commit"),
    }


def _validate_comparison_context(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Exige contexto común (benchmark, dataset y git) entre modelos."""
    benchmark_signatures = {
        _canonical_signature(entry["benchmark"]) for entry in entries
    }
    if len(benchmark_signatures) != 1:
        raise ValueError("Configuración de benchmark inconsistente entre modelos")

    dataset_signatures = {
        _canonical_signature(_common_dataset_signature(entry["dataset_signature"]))
        for entry in entries
    }
    if len(dataset_signatures) != 1:
        raise ValueError("dataset_signature inconsistente entre modelos")

    git_commits = {
        entry["git_commit"] for entry in entries if entry.get("git_commit") is not None
    }
    if len(git_commits) > 1:
        raise ValueError(
            f"Commits de git inconsistentes entre runs: {sorted(git_commits)}"
        )

    return {
        "benchmark": entries[0]["benchmark"],
        "dataset_signature": _common_dataset_signature(entries[0]["dataset_signature"]),
        "git_commit": next(iter(git_commits)) if git_commits else None,
    }


def _rank_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ordena los resúmenes y asigna ranking."""
    ranked = sorted(
        entries,
        key=lambda entry: (
            _safe_metric(entry["metrics"], PRIMARY_METRIC),
            _safe_metric(entry["metrics"], TIE_BREAKERS[0]),
            _safe_metric(entry["metrics"], TIE_BREAKERS[1]),
            _safe_metric(entry["metrics"], TIE_BREAKERS[2]),
            entry["model"],
        ),
        reverse=True,
    )
    for rank, entry in enumerate(ranked, start=1):
        entry["rank"] = rank
    return ranked


def _build_recommendation(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Sección de ganador del resumen oficial."""
    winner = entries[0]
    return {
        "winner": winner["model"],
        "metric": PRIMARY_METRIC,
        "macro_f1_mean": winner["metrics"][PRIMARY_METRIC],
        "macro_f1_std": winner["metrics"][f"{PRIMARY_METRIC}_std"],
        "best_seed": winner["best_seed"],
        "run_count": winner["run_count_valid"],
        "reason": "mayor macro_f1 medio entre los runs oficiales solicitados",
    }


def _build_markdown(
    *,
    entries: list[dict[str, Any]],
    requested_seeds: list[int],
    comparison_context: dict[str, Any],
    recommendation: dict[str, Any],
) -> str:
    """Renderiza el resumen oficial en Markdown."""
    benchmark = comparison_context["benchmark"]
    dataset_signature = comparison_context["dataset_signature"]
    git_commit = comparison_context["git_commit"]

    lines = [
        "# Resumen del benchmark",
        "",
        (
            f"Ganador oficial: **{recommendation['winner']}** "
            f"(`{PRIMARY_METRIC}`={recommendation['macro_f1_mean']:.4f}"
            f" ± {recommendation['macro_f1_std']:.4f})."
        ),
        "",
        f"- Benchmark: `{benchmark.get('benchmark_id')}`",
        f"- Split: `{benchmark.get('split')}`",
        f"- Dataset: `{dataset_signature.get('dataset_id')}` `{dataset_signature.get('dataset_version')}`",
        f"- Huella de flujos de train: `{dataset_signature.get('train_flow_id_fingerprint')}`",
        f"- Seeds agregadas: {', '.join(str(seed) for seed in requested_seeds)}",
        f"- Métrica primaria: `{PRIMARY_METRIC}`",
        "- Desempate: " + ", ".join(f"`{metric}`" for metric in TIE_BREAKERS),
    ]
    if git_commit is not None:
        lines.append(f"- Git commit: `{git_commit}`")

    lines.extend(
        [
            "",
            "| Posición | Modelo | Macro F1 | Weighted F1 | Balanced Acc | Accuracy | Mejor seed | Peor seed | Válidas / Solicitadas |",
            "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |",
        ]
    )
    for entry in entries:
        metrics = entry["metrics"]
        lines.append(
            (
                "| {rank} | {model} | {macro_f1} | {weighted_f1} | {balanced_accuracy} | "
                "{accuracy} | {best_seed} | {worst_seed} | {valid_runs} / {requested_runs} |"
            ).format(
                rank=entry["rank"],
                model=entry["model"],
                macro_f1=_format_metric_with_std(metrics, PRIMARY_METRIC),
                weighted_f1=_format_metric_with_std(metrics, "weighted_f1"),
                balanced_accuracy=_format_metric_with_std(metrics, "balanced_accuracy"),
                accuracy=_format_metric_with_std(metrics, "accuracy"),
                best_seed=entry["best_seed"],
                worst_seed=entry["worst_seed"],
                valid_runs=entry["run_count_valid"],
                requested_runs=entry["run_count_requested"],
            )
        )

    return "\n".join(lines) + "\n"


def compare_results(
    results_dir: Path | None = None,
    seeds: Sequence[int] | None = None,
    repetitions: int | None = None,
) -> tuple[Path, Path]:
    """Agrega los runs oficiales y escribe el resumen final."""
    results_dir = Path(results_dir or PATHS["RESULTS"])
    requested_seeds = resolve_requested_seeds(
        seeds=seeds,
        repetitions=repetitions,
        default_seeds=BENCHMARK_SEEDS,
        allow_all_available=False,
    )

    entries = [
        _load_model_entry(
            model_name=model_name,
            results_dir=results_dir,
            requested_seeds=requested_seeds,
        )
        for model_name in ORDERED_MODELS
    ]
    ranked_entries = _rank_entries(entries)
    comparison_context = _validate_comparison_context(ranked_entries)
    recommendation = _build_recommendation(ranked_entries)

    payload = {
        "primary_metric": PRIMARY_METRIC,
        "tie_breakers": list(TIE_BREAKERS),
        "generated_at": date.today().isoformat(),
        "requested_seeds": list(requested_seeds),
        "expected_models": list(ORDERED_MODELS),
        "benchmark": comparison_context["benchmark"],
        "dataset_signature": comparison_context["dataset_signature"],
        "git_commit": comparison_context["git_commit"],
        "models": ranked_entries,
        "recommendation": recommendation,
    }
    markdown = _build_markdown(
        entries=ranked_entries,
        requested_seeds=list(requested_seeds),
        comparison_context=comparison_context,
        recommendation=recommendation,
    )

    # Mantenemos un único contrato canónico en el root de resultados.
    for legacy_name in ("leaderboard.json", "leaderboard.md"):
        legacy_path = results_dir / legacy_name
        if legacy_path.exists():
            legacy_path.unlink()

    summary_json = results_dir / "benchmark_summary.json"
    summary_md = results_dir / "benchmark_summary.md"
    with open(summary_json, "w") as file_obj:
        json.dump(payload, file_obj, indent=2)
    summary_md.write_text(markdown)
    return summary_json, summary_md


def main() -> None:
    """Entrypoint CLI para la agregación oficial del benchmark."""
    parser = argparse.ArgumentParser(
        description="Agrega los resultados oficiales y genera benchmark_summary.*",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PATHS["RESULTS"],
        help=f"Root de resultados (default: {PATHS['RESULTS']}).",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Seeds explícitas a agregar.",
    )
    seed_group.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help=(
            "Número de seeds oficiales a agregar usando el prefijo de "
            f"BENCHMARK_SEEDS={BENCHMARK_SEEDS}."
        ),
    )
    args = parser.parse_args()

    compare_results(
        results_dir=args.results_dir,
        seeds=args.seeds,
        repetitions=args.repetitions,
    )


if __name__ == "__main__":
    main()
