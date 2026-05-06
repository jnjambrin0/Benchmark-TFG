"""Publica un pack de evidencia curado y git-friendly desde un root oficial."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import NUM_CLASSES
from src.utils.run_artifacts import validate_success_run_artifacts

ORDERED_MODELS = ("mlp", "gatv2", "hagnn")
EXPECTED_SEEDS = (42, 43, 44)
EXPECTED_DEVICE = "cpu"
EXPECTED_EARLY_STOPPING_METRIC = "val_macro_f1"
ROOT_ARTIFACTS = ("benchmark_summary.json", "benchmark_summary.md")
RUN_ARTIFACTS = (
    "metadata.json",
    "metrics.json",
    "val_metrics.json",
    "test_metrics.json",
    "f1_per_class.json",
    "val_f1_per_class.json",
    "test_f1_per_class.json",
    "confusion_matrix.npy",
    "val_confusion_matrix.npy",
    "test_confusion_matrix.npy",
)

__all__ = ["publish_official_benchmark_evidence", "main"]


def _load_json(path: Path) -> dict[str, Any]:
    with open(path) as file_obj:
        payload = json.load(file_obj)
    if not isinstance(payload, dict):
        raise ValueError(f"Se esperaba un objeto JSON en {path}, recibido {type(payload).__name__}")
    return payload


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _relative_to_root(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


def _effective_device(metadata: dict[str, Any]) -> str | None:
    training_config = metadata.get("training_config")
    if isinstance(training_config, dict):
        value = training_config.get("device_resolved")
        if isinstance(value, str) and value:
            return value
    runtime_diagnostics = metadata.get("runtime_diagnostics")
    if isinstance(runtime_diagnostics, dict):
        value = runtime_diagnostics.get("device_resolved")
        if isinstance(value, str) and value:
            return value
    return None


def _seed_dirs_for_model(results_dir: Path, model_name: str) -> list[Path]:
    model_dir = results_dir / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Falta el directorio oficial del modelo: {model_dir}")
    return sorted(path for path in model_dir.iterdir() if path.is_dir())


def _validate_summary_payload(summary: dict[str, Any]) -> None:
    if summary.get("requested_seeds") != list(EXPECTED_SEEDS):
        raise ValueError(
            f"requested_seeds esperadas={list(EXPECTED_SEEDS)}, recibido {summary.get('requested_seeds')}"
        )
    if summary.get("expected_models") != list(ORDERED_MODELS):
        raise ValueError(
            f"expected_models esperados={list(ORDERED_MODELS)}, recibido {summary.get('expected_models')}"
        )
    models = summary.get("models")
    if not isinstance(models, list) or sorted(entry.get("model") for entry in models) != sorted(ORDERED_MODELS):
        raise ValueError("benchmark_summary.json debe contener los tres modelos oficiales")


def publish_official_benchmark_evidence(
    *,
    results_dir: Path | str,
    output_dir: Path | str,
) -> tuple[Path, Path]:
    """Valida un root oficial y publica un pack de evidencia curado."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)

    if results_dir == output_dir:
        raise ValueError("results_dir y output_dir deben ser distintos")

    summary_json_path = results_dir / ROOT_ARTIFACTS[0]
    summary_md_path = results_dir / ROOT_ARTIFACTS[1]
    if not summary_json_path.exists() or not summary_md_path.exists():
        raise FileNotFoundError(
            "El root oficial debe contener benchmark_summary.json y benchmark_summary.md"
        )

    summary = _load_json(summary_json_path)
    _validate_summary_payload(summary)

    run_records: list[dict[str, Any]] = []
    git_commits: set[str] = set()

    for model_name in ORDERED_MODELS:
        seed_dirs = _seed_dirs_for_model(results_dir, model_name)
        seed_names = [path.name for path in seed_dirs]
        expected_names = [f"seed_{seed}" for seed in EXPECTED_SEEDS]
        if seed_names != expected_names:
            raise ValueError(
                f"{model_name} debe contener exactamente {expected_names}, recibido {seed_names}"
            )

        for seed in EXPECTED_SEEDS:
            run_dir = results_dir / model_name / f"seed_{seed}"
            validated = validate_success_run_artifacts(
                run_dir,
                model_name=model_name,
                seed=seed,
                num_classes=NUM_CLASSES,
            )
            metadata = validated["metadata"]
            benchmark = metadata.get("benchmark", {})
            effective_device = _effective_device(metadata)
            if benchmark.get("early_stopping_metric") != EXPECTED_EARLY_STOPPING_METRIC:
                raise ValueError(
                    f"{run_dir} debe usar {EXPECTED_EARLY_STOPPING_METRIC}, "
                    f"recibido {benchmark.get('early_stopping_metric')!r}"
                )
            if effective_device != EXPECTED_DEVICE:
                raise ValueError(
                    f"{run_dir} debe resolver a {EXPECTED_DEVICE}, recibido {effective_device!r}"
                )

            git_commit = metadata.get("git_commit")
            if not isinstance(git_commit, str) or not git_commit:
                raise ValueError(f"A {run_dir} le falta git_commit en metadata.json")
            git_commits.add(git_commit)

            run_records.append(
                {
                    "model": model_name,
                    "seed": seed,
                    "run_dir": run_dir,
                    "metadata": metadata,
                    "metrics": validated["metrics"],
                    "device_resolved": effective_device,
                }
            )

    if len(git_commits) != 1:
        raise ValueError(f"La evidencia curada exige un único git_commit en los runs, recibido {sorted(git_commits)}")
    git_commit = next(iter(git_commits))
    if summary.get("git_commit") != git_commit:
        raise ValueError(
            f"benchmark_summary.json git_commit={summary.get('git_commit')!r} "
            f"no coincide con el metadata de los runs {git_commit!r}"
        )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    copied_files: list[str] = []
    for artifact_name in ROOT_ARTIFACTS:
        source = results_dir / artifact_name
        destination = output_dir / artifact_name
        _copy_file(source, destination)
        copied_files.append(_relative_to_root(destination, output_dir))

    for record in run_records:
        for artifact_name in RUN_ARTIFACTS:
            source = record["run_dir"] / artifact_name
            destination = output_dir / record["model"] / f"seed_{record['seed']}" / artifact_name
            _copy_file(source, destination)
            copied_files.append(_relative_to_root(destination, output_dir))

    manifest = {
        "package_id": output_dir.name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_results_dir": str(results_dir),
        "source_git_commit": git_commit,
        "benchmark": summary.get("benchmark"),
        "dataset_signature": summary.get("dataset_signature"),
        "requested_seeds": list(EXPECTED_SEEDS),
        "expected_models": list(ORDERED_MODELS),
        "device_policy": {model_name: EXPECTED_DEVICE for model_name in ORDERED_MODELS},
        "copied_root_artifacts": list(ROOT_ARTIFACTS),
        "copied_run_artifacts": list(RUN_ARTIFACTS),
        "copied_file_count": len(copied_files),
        "models": summary.get("models"),
        "recommendation": summary.get("recommendation"),
    }
    with open(output_dir / "manifest.json", "w") as file_obj:
        json.dump(manifest, file_obj, indent=2)

    lines = [
        "# Official Benchmark Evidence Pack",
        "",
        "Curated, versioned copy of the official academic-review rerun.",
        "",
        f"- Source results root: `{results_dir}`",
        f"- Source git commit: `{git_commit}`",
        f"- Benchmark: `{summary['benchmark']['benchmark_id']}`",
        f"- Split: `{summary['benchmark']['split']}`",
        f"- Seeds: {', '.join(str(seed) for seed in EXPECTED_SEEDS)}",
        f"- Device: `{EXPECTED_DEVICE}` for `MLP`, `GATv2`, `HAGNN`",
        "",
        "Included artifacts:",
        "",
        "- Root summary: `benchmark_summary.json`, `benchmark_summary.md`",
        "- Per run: `metadata.json`, metrics for `val` and `test`, per-class F1 for `val` and `test`, and confusion matrices",
        "",
        "Excluded on purpose:",
        "",
        "- `best.pt` checkpoints",
        "- `history.json` training histories",
        "- Any other operational file from `results/`",
        "",
        "Use `manifest.json` as the machine-readable entrypoint for this pack.",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines))
    return output_dir / "manifest.json", output_dir / "README.md"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Publica un pack curado de evidencia desde un root oficial del benchmark.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Root del benchmark oficial ya cerrado.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directorio versionado donde publicar el pack curado.",
    )
    args = parser.parse_args()
    publish_official_benchmark_evidence(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
