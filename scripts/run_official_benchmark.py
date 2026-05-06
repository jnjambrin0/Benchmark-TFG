"""Ejecuta el benchmark oficial multi-seed de extremo a extremo."""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_SEEDS, DEVICE_POLICY_CHOICES, NUM_CLASSES, PATHS
from src.data.graph_audit import validate_graph_audit_artifacts_against_graph_root
from src.utils.run_artifacts import resolve_requested_seeds, validate_success_run_artifacts
from src.utils.split_composition import validate_split_composition_artifacts_against_processed_splits

logger = logging.getLogger(__name__)

ORDERED_MODELS = ("mlp", "gatv2", "hagnn")

__all__ = ["run_official_benchmark", "main"]


def _load_script_module(module_name: str) -> Any:
    """Carga uno de los scripts hermanos de ``scripts/``."""
    if module_name in sys.modules:
        return sys.modules[module_name]

    script_path = SCRIPT_ROOT / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"No se pudo cargar el módulo {module_name} desde {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def _resolve_output_dir(results_dir: Path, model_name: str, seed: int) -> Path:
    """Directorio de salida canónico para un run."""
    return results_dir / model_name / f"seed_{seed}"


def _train_one_run(
    *,
    model_name: str,
    seed: int,
    processed_dir: Path,
    graphs_dir: Path,
    output_dir: Path,
    tabular_device_policy: str | None = None,
    graph_device_policy: str | None = None,
    graph_batch_size: int | None = None,
    graph_batch_budget: int | None = None,
    graph_batch_budget_metric: str | None = None,
    graph_accumulation_steps: int | None = None,
    graph_mps_memory_telemetry: bool | None = None,
    graph_mps_memory_telemetry_interval: int | None = None,
    graph_mps_memory_fraction: float | None = None,
) -> None:
    """Lanza un trabajo de entrenamiento oficial."""
    if model_name == "mlp":
        train_tabular_module = _load_script_module("train_tabular")
        train_tabular_module.train_tabular(
            model_name="mlp",
            data_dir=processed_dir,
            output_dir=output_dir,
            seed=seed,
            device_policy=tabular_device_policy,
        )
        return

    train_graph_module = _load_script_module("train_graph")
    train_graph_module.train_graph(
        model_name=model_name,
        graphs_dir=graphs_dir,
        processed_dir=processed_dir,
        output_dir=output_dir,
        seed=seed,
        device_policy=graph_device_policy,
        batch_size=graph_batch_size,
        batch_budget=graph_batch_budget,
        batch_budget_metric=graph_batch_budget_metric,
        accumulation_steps=graph_accumulation_steps,
        mps_memory_telemetry=graph_mps_memory_telemetry,
        mps_memory_telemetry_interval=graph_mps_memory_telemetry_interval,
        mps_memory_fraction=graph_mps_memory_fraction,
    )


def _can_reuse_existing_run(output_dir: Path, model_name: str, seed: int) -> bool:
    """True solo si el run existente está completo y es consistente."""
    try:
        validate_success_run_artifacts(
            output_dir,
            model_name=model_name,
            seed=seed,
            num_classes=NUM_CLASSES,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning(
            "Run existente %s seed=%d obsoleto o incompleto; se relanza (%s)",
            model_name,
            seed,
            exc,
        )
        return False
    return True


def run_official_benchmark(
    *,
    seeds: list[int] | None = None,
    repetitions: int | None = None,
    processed_dir: Path | None = None,
    graphs_dir: Path | None = None,
    results_dir: Path | None = None,
    skip_existing: bool = False,
    tabular_device_policy: str | None = None,
    graph_device_policy: str | None = None,
    graph_batch_size: int | None = None,
    graph_batch_budget: int | None = None,
    graph_batch_budget_metric: str | None = None,
    graph_accumulation_steps: int | None = None,
    graph_mps_memory_telemetry: bool | None = None,
    graph_mps_memory_telemetry_interval: int | None = None,
    graph_mps_memory_fraction: float | None = None,
) -> tuple[Path, Path]:
    """Ejecuta el benchmark oficial multi-seed y agrega los resultados."""
    selected_seeds = resolve_requested_seeds(
        seeds=seeds,
        repetitions=repetitions,
        default_seeds=BENCHMARK_SEEDS,
    )
    processed_dir = Path(processed_dir or PATHS["DATA_PROCESSED"])
    graphs_dir = Path(graphs_dir or PATHS["DATA_GRAPHS"])
    results_dir = Path(results_dir or PATHS["RESULTS"])
    results_dir.mkdir(parents=True, exist_ok=True)
    validate_split_composition_artifacts_against_processed_splits(processed_dir)
    validate_graph_audit_artifacts_against_graph_root(graphs_dir)

    for model_name in ORDERED_MODELS:
        for seed in selected_seeds:
            output_dir = _resolve_output_dir(results_dir, model_name, seed)
            if skip_existing and output_dir.exists():
                if _can_reuse_existing_run(output_dir, model_name, seed):
                    logger.info("Saltando run existente %s seed=%d", model_name, seed)
                    continue

            logger.info("Ejecutando %s seed=%d", model_name, seed)
            _train_one_run(
                model_name=model_name,
                seed=seed,
                processed_dir=processed_dir,
                graphs_dir=graphs_dir,
                output_dir=output_dir,
                tabular_device_policy=tabular_device_policy,
                graph_device_policy=graph_device_policy,
                graph_batch_size=graph_batch_size,
                graph_batch_budget=graph_batch_budget,
                graph_batch_budget_metric=graph_batch_budget_metric,
                graph_accumulation_steps=graph_accumulation_steps,
                graph_mps_memory_telemetry=graph_mps_memory_telemetry,
                graph_mps_memory_telemetry_interval=graph_mps_memory_telemetry_interval,
                graph_mps_memory_fraction=graph_mps_memory_fraction,
            )

    compare_results_module = _load_script_module("compare_results")
    return compare_results_module.compare_results(
        results_dir=results_dir,
        seeds=selected_seeds,
    )


def main() -> None:
    """Entrypoint CLI del runner oficial del benchmark."""
    parser = argparse.ArgumentParser(
        description="Ejecuta el benchmark oficial multi-seed y agrega los resultados",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Seeds oficiales a ejecutar.",
    )
    seed_group.add_argument(
        "--repetitions",
        type=int,
        default=None,
        help=(
            "Número de seeds oficiales a ejecutar usando el prefijo de "
            f"BENCHMARK_SEEDS={BENCHMARK_SEEDS}."
        ),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PATHS["DATA_PROCESSED"],
        help=f"Layout tabular procesado (default: {PATHS['DATA_PROCESSED']}).",
    )
    parser.add_argument(
        "--graphs-dir",
        type=Path,
        default=PATHS["DATA_GRAPHS"],
        help=f"Root de grafos (default: {PATHS['DATA_GRAPHS']}).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=PATHS["RESULTS"],
        help=f"Root de resultados (default: {PATHS['RESULTS']}).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reutiliza runs ya completados si sus artefactos pasan validación.",
    )
    parser.add_argument(
        "--tabular-device",
        choices=DEVICE_POLICY_CHOICES,
        default=None,
        help="Politica oficial de device para el baseline tabular.",
    )
    parser.add_argument(
        "--graph-device",
        choices=DEVICE_POLICY_CHOICES,
        default=None,
        help="Politica oficial de device para los modelos de grafo.",
    )
    parser.add_argument(
        "--graph-batch-size",
        type=int,
        default=None,
        help="Micro-batch maximo de grafos para el runner oficial.",
    )
    parser.add_argument(
        "--graph-batch-budget",
        type=int,
        default=None,
        help="Presupuesto exacto por micro-batch para el runner oficial.",
    )
    parser.add_argument(
        "--graph-batch-budget-metric",
        choices=["num_edges", "num_nodes"],
        default=None,
        help="Metrica de presupuesto exacto usada por el runner oficial.",
    )
    parser.add_argument(
        "--graph-accumulation-steps",
        type=int,
        default=None,
        help="Gradient accumulation para los modelos de grafo.",
    )
    parser.add_argument(
        "--graph-mps-memory-telemetry",
        action="store_true",
        default=None,
        help=(
            "Activa telemetria de memoria del proceso y contadores MPS "
            "cuando aplique para los modelos de grafo."
        ),
    )
    parser.add_argument(
        "--graph-mps-memory-telemetry-interval",
        type=int,
        default=None,
        help="Intervalo de batches para la telemetria de memoria de grafos.",
    )
    parser.add_argument(
        "--graph-mps-memory-fraction",
        type=float,
        default=None,
        help="Fraccion MPS por proceso para los modelos de grafo.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_official_benchmark(
        seeds=args.seeds,
        repetitions=args.repetitions,
        processed_dir=args.processed_dir,
        graphs_dir=args.graphs_dir,
        results_dir=args.results_dir,
        skip_existing=args.skip_existing,
        tabular_device_policy=args.tabular_device,
        graph_device_policy=args.graph_device,
        graph_batch_size=args.graph_batch_size,
        graph_batch_budget=args.graph_batch_budget,
        graph_batch_budget_metric=args.graph_batch_budget_metric,
        graph_accumulation_steps=args.graph_accumulation_steps,
        graph_mps_memory_telemetry=args.graph_mps_memory_telemetry,
        graph_mps_memory_telemetry_interval=args.graph_mps_memory_telemetry_interval,
        graph_mps_memory_fraction=args.graph_mps_memory_fraction,
    )


if __name__ == "__main__":
    main()
