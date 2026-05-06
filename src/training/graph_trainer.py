"""GraphTrainer: trainer para GNN sobre grafos bipartitos con flow_mask."""

import gc
import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.config import GNN_TRAINING_DEFAULTS
from src.data import move_graph_batch_to_device
from src.training.metrics import MetricsCalculator
from src.training.trainer import NonFiniteTrainingError, Trainer
from src.utils.mps import capture_mps_memory_snapshot, format_mps_memory_snapshot
from src.utils.process_memory import (
    capture_process_memory_snapshot,
    format_process_memory_snapshot,
)

logger = logging.getLogger(__name__)

__all__ = ["GraphTrainer"]


def _summarize_int_series(values: list[int]) -> dict[str, int]:
    """Estadísticos compactos min/p50/p95/max de una serie de enteros."""
    if not values:
        return {"min": 0, "p50": 0, "p95": 0, "max": 0}
    ordered = sorted(int(value) for value in values)
    p50_index = (len(ordered) - 1) // 2
    p95_index = min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "min": ordered[0],
        "p50": ordered[p50_index],
        "p95": ordered[p95_index],
        "max": ordered[-1],
    }


def _format_int_series_summary(values: list[int]) -> str:
    summary = _summarize_int_series(values)
    return (
        f"min={summary['min']} p50={summary['p50']} "
        f"p95={summary['p95']} max={summary['max']}"
    )


class GraphTrainer(Trainer):
    """Trainer para GNN sobre grafos bipartitos host-flow-host.

    Hereda ``fit()``, early stopping y checkpoint de :class:`Trainer`. Sobreescribe
    ``train_epoch()`` y ``evaluate()`` para iterar sobre objetos ``Batch`` de PyG
    y calcular loss/métricas únicamente sobre los nodos-flujo (``flow_mask``).
    Aplica gradient accumulation para reducir el pico de RAM sin alterar el
    batch efectivo.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: PyGDataLoader,
        val_loader: PyGDataLoader,
        loss_fn: nn.Module,
        optimizer: Optimizer,
        metrics: MetricsCalculator,
        device: torch.device,
        config: dict[str, Any] | None = None,
        scheduler: LRScheduler | None = None,
    ) -> None:
        merged_config = {**GNN_TRAINING_DEFAULTS, **(config or {})}
        super().__init__(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            metrics=metrics,
            device=device,
            config=merged_config,
            scheduler=scheduler,
        )
        self.accumulation_steps: int = int(self.config.get("accumulation_steps", 1))
        self.max_grad_norm: float = float(self.config.get("max_grad_norm", 1.0))
        self.max_graphs_per_batch: int = int(
            self.config.get("max_graphs_per_batch", self.config.get("batch_size", 1))
        )
        self.batch_budget_metric: str = str(
            self.config.get("batch_budget_metric", "num_edges")
        )
        self.batch_budget_limit: int | None = (
            None
            if self.config.get("batch_budget_limit") is None
            else int(self.config.get("batch_budget_limit"))
        )
        self.mps_memory_telemetry_enabled: bool = bool(
            self.config.get("mps_memory_telemetry_enabled", False)
        )
        self.mps_memory_telemetry_interval: int = int(
            self.config.get("mps_memory_telemetry_interval", 100)
        )
        if self.mps_memory_telemetry_interval <= 0:
            raise ValueError(
                "mps_memory_telemetry_interval debe ser > 0, recibido "
                f"{self.mps_memory_telemetry_interval}"
            )
        self.batch_spec = getattr(self.train_loader.dataset, "batch_spec", None)
        self.runtime_metadata = getattr(
            self.train_loader.dataset,
            "runtime_metadata",
            None,
        )
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if batch_sampler is not None:
            self.max_graphs_per_batch = int(
                getattr(batch_sampler, "max_graphs_per_batch", self.max_graphs_per_batch)
            )
            self.batch_budget_metric = str(
                getattr(batch_sampler, "budget_metric", self.batch_budget_metric)
            )
            sampler_budget_limit = getattr(batch_sampler, "batch_budget_limit", None)
            if sampler_budget_limit is not None:
                self.batch_budget_limit = int(sampler_budget_limit)
        self.process_rss_peak_bytes: int | None = None
        self.process_uss_peak_bytes: int | None = None
        self.process_phys_footprint_peak_bytes: int | None = None
        self.process_phys_footprint_peak_observed_bytes: int | None = None
        self.mps_current_allocated_peak_bytes: int | None = None
        self.mps_driver_allocated_peak_bytes: int | None = None
        self.mps_recommended_max_memory_bytes: int | None = None
        self._mps_memory_telemetry_warned = False
        if (
            self.device.type == "mps"
            and getattr(self.model, "__class__", None).__name__ == "GATv2FlowClassifier"
        ):
            logger.warning(
                "GATv2 corriendo en MPS explícito. Esta ruta es experimental e "
                "insegura en Apple Silicon: el forward puede crecer phys_footprint "
                "aunque torch.mps.current_allocated_memory() permanezca bajo."
            )
        self._log_batch_budget_summary()

    def _move_batch_to_device(self, batch: Any):
        return move_graph_batch_to_device(
            batch,
            self.device,
            self.batch_spec,
            runtime_metadata=self.runtime_metadata,
        )

    def _zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)

    def _update_peak(self, attr_name: str, value: int) -> None:
        current = getattr(self, attr_name)
        resolved = int(value)
        if current is None or resolved > current:
            setattr(self, attr_name, resolved)

    def _log_memory_telemetry(self, stage: str) -> None:
        """Registra RSS del proceso y, si aplica, la telemetría del allocator MPS."""
        if not self.mps_memory_telemetry_enabled:
            return

        process_snapshot = capture_process_memory_snapshot()
        self._update_peak("process_rss_peak_bytes", process_snapshot.rss_bytes)
        self._update_peak("process_uss_peak_bytes", process_snapshot.uss_bytes)
        if process_snapshot.phys_footprint_bytes is not None:
            self._update_peak(
                "process_phys_footprint_peak_bytes",
                process_snapshot.phys_footprint_bytes,
            )
        if process_snapshot.phys_footprint_peak_bytes is not None:
            self._update_peak(
                "process_phys_footprint_peak_observed_bytes",
                process_snapshot.phys_footprint_peak_bytes,
            )
        logger.info(
            "Memoria proceso [%s]: %s",
            stage,
            format_process_memory_snapshot(process_snapshot),
        )

        if self.device.type != "mps":
            return

        snapshot = capture_mps_memory_snapshot(self.device)
        if snapshot is None:
            if not self._mps_memory_telemetry_warned:
                logger.warning(
                    "Telemetría de memoria MPS no disponible con device=%s; "
                    "se continuará solo con RSS del proceso",
                    self.device,
                )
                self._mps_memory_telemetry_warned = True
            return

        self._update_peak(
            "mps_current_allocated_peak_bytes",
            snapshot.current_allocated_memory,
        )
        self._update_peak(
            "mps_driver_allocated_peak_bytes",
            snapshot.driver_allocated_memory,
        )
        self._update_peak(
            "mps_recommended_max_memory_bytes",
            snapshot.recommended_max_memory,
        )
        logger.info(
            "Memoria MPS [%s]: %s",
            stage,
            format_mps_memory_snapshot(snapshot),
        )

    def _log_batch_budget_summary(self) -> None:
        """Loguea la política dinámica del batch sampler y la distribución esperada."""
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if batch_sampler is None or not hasattr(batch_sampler, "sample_costs"):
            return

        graph_costs = list(batch_sampler.sample_costs)
        batch_costs = list(getattr(batch_sampler, "batch_costs", []))
        logger.info(
            "Política de batches: metric=%s limit=%s max_graphs=%d graphs=%d batches=%d "
            "oversized_singletons=%d graph_costs[%s] batch_costs[%s]",
            self.batch_budget_metric,
            self.batch_budget_limit,
            self.max_graphs_per_batch,
            len(graph_costs),
            len(batch_costs),
            int(getattr(batch_sampler, "oversized_batch_count", 0)),
            _format_int_series_summary(graph_costs),
            _format_int_series_summary(batch_costs),
        )

    def _describe_batch(self, batch: Any) -> dict[str, int]:
        num_graphs = int(getattr(batch, "num_graphs", 1))
        num_nodes = int(batch.x.shape[0])
        num_edges = int(batch.edge_index.shape[1])
        if self.batch_budget_metric == "num_nodes":
            budget_used = num_nodes
        else:
            budget_used = num_edges
        return {
            "num_graphs": num_graphs,
            "num_nodes": num_nodes,
            "num_edges": num_edges,
            "budget_used": budget_used,
        }

    def get_runtime_diagnostics(self) -> dict[str, int | bool | None]:
        """Diagnóstico agregado de memoria para un run."""
        return {
            "telemetry_enabled": bool(self.mps_memory_telemetry_enabled),
            "telemetry_interval": int(self.mps_memory_telemetry_interval),
            "process_rss_peak_bytes": (
                None
                if self.process_rss_peak_bytes is None
                else int(self.process_rss_peak_bytes)
            ),
            "process_uss_peak_bytes": (
                None
                if self.process_uss_peak_bytes is None
                else int(self.process_uss_peak_bytes)
            ),
            "process_phys_footprint_peak_bytes": (
                None
                if self.process_phys_footprint_peak_bytes is None
                else int(self.process_phys_footprint_peak_bytes)
            ),
            "process_phys_footprint_peak_observed_bytes": (
                None
                if self.process_phys_footprint_peak_observed_bytes is None
                else int(self.process_phys_footprint_peak_observed_bytes)
            ),
            "mps_current_allocated_peak_bytes": (
                None
                if self.mps_current_allocated_peak_bytes is None
                else int(self.mps_current_allocated_peak_bytes)
            ),
            "mps_driver_allocated_peak_bytes": (
                None
                if self.mps_driver_allocated_peak_bytes is None
                else int(self.mps_driver_allocated_peak_bytes)
            ),
            "mps_recommended_max_memory_bytes": (
                None
                if self.mps_recommended_max_memory_bytes is None
                else int(self.mps_recommended_max_memory_bytes)
            ),
        }

    def train_epoch(self) -> float:
        """Una época completa sobre grafos.

        Itera batches de PyG, calcula loss solo sobre nodos-flow y aplica
        gradient accumulation. Si ``fail_on_nonfinite=True`` aborta al ver
        logits/loss no finitos; en caso contrario salta el batch y descarta
        sus gradientes. Aplica clipping antes de cada ``optimizer.step()``.
        """
        self.model.train()
        total_loss = 0.0
        n_valid = 0

        self._zero_grad()
        self._log_memory_telemetry("train_epoch_start")

        num_batches = len(self.train_loader)
        for i, batch in enumerate(self.train_loader, 1):
            batch = self._move_batch_to_device(batch)
            batch_description = self._describe_batch(batch)
            logits = self.model(batch)
            if not torch.isfinite(logits).all():
                self._zero_grad()
                self._handle_nonfinite_batch(i, "logits")
                del batch, batch_description, logits
                self._clear_memory()
                continue
            flow_labels = batch.y[batch.flow_mask]
            loss = self.loss_fn(logits, flow_labels)

            if not torch.isfinite(loss):
                self._zero_grad()
                self._handle_nonfinite_batch(i, "loss")
                del batch, batch_description, logits, flow_labels, loss
                self._clear_memory()
                continue

            (loss / self.accumulation_steps).backward()

            total_loss += float(loss.detach().item())
            n_valid += 1

            if i == 1 or i % self.mps_memory_telemetry_interval == 0:
                self._log_memory_telemetry(f"train_batch_{i}")

            if i % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.max_grad_norm,
                )
                self.optimizer.step()
                self._zero_grad()
                self._clear_memory()

            if i % 100 == 0 or i == 1:
                avg_loss = total_loss / max(n_valid, 1)
                logger.info(
                    "  batch %d/%d loss=%.4f graphs=%d nodes=%d edges=%d budget=%d/%s",
                    i,
                    num_batches,
                    avg_loss,
                    batch_description["num_graphs"],
                    batch_description["num_nodes"],
                    batch_description["num_edges"],
                    batch_description["budget_used"],
                    (
                        str(self.batch_budget_limit)
                        if self.batch_budget_limit is not None
                        else "none"
                    ),
                )

            del batch, batch_description, logits, flow_labels, loss
            self._clear_device_cache()

        # Vacía la ventana de acumulación si quedó incompleta.
        if n_valid > 0 and n_valid % self.accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=self.max_grad_norm,
            )
            self.optimizer.step()
            self._zero_grad()
            self._clear_memory()

        self._log_memory_telemetry("train_epoch_end")
        if n_valid == 0:
            return float("nan")
        return total_loss / n_valid

    def _handle_nonfinite_batch(self, batch_index: int, field: str) -> None:
        message = f"Estado no finito en batch {batch_index}: {field}"
        if self.fail_on_nonfinite:
            raise NonFiniteTrainingError(message)
        logger.warning(message)

    def _on_epoch_end(self, epoch: int, record: dict) -> None:
        """Registra las curvaturas si el modelo las expone."""
        if hasattr(self.model, "get_curvatures"):
            curvatures = self.model.get_curvatures()
            record["curvatures"] = curvatures
            logger.info(
                "Epoch %d curvaturas: %s",
                epoch,
                [f"{c:.4f}" for c in curvatures],
            )

    def _clear_memory(self) -> None:
        """Libera caché del acelerador y fuerza GC para evitar fragmentación."""
        gc.collect()
        self._clear_device_cache()

    def _clear_device_cache(self) -> None:
        if self.device.type == "mps" and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()

    def evaluate(self, loader: PyGDataLoader) -> dict:
        """Evaluación acumulando matriz de confusión por batch."""

        self.model.eval()
        confusion_matrix_accum: np.ndarray | None = None
        self._log_memory_telemetry("eval_start")

        with torch.inference_mode():
            for batch_index, batch in enumerate(loader, 1):
                batch = self._move_batch_to_device(batch)
                logits = self.model(batch)
                if not torch.isfinite(logits).all():
                    message = (
                        "Estado no finito en evaluación, batch "
                        f"{batch_index}: logits"
                    )
                    if self.fail_on_nonfinite:
                        raise NonFiniteTrainingError(message)
                    logger.warning(message)
                    del batch, logits
                    self._clear_memory()
                    continue
                flow_labels = batch.y[batch.flow_mask].detach().cpu()
                preds = logits.argmax(dim=1).detach().cpu()
                batch_cm = self.metrics.compute_confusion_matrix(flow_labels, preds)
                if confusion_matrix_accum is None:
                    confusion_matrix_accum = batch_cm
                else:
                    confusion_matrix_accum += batch_cm
                del batch, logits, flow_labels, preds, batch_cm
                self._clear_device_cache()

        if confusion_matrix_accum is None:
            raise RuntimeError("GraphTrainer.evaluate no recogió ningún batch finito")

        result = self.metrics.compute_from_confusion_matrix(confusion_matrix_accum)
        self._clear_memory()
        self._log_memory_telemetry("eval_end")
        return result
