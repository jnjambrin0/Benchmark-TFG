"""Trainer genérico: bucle train/eval, early stopping y checkpoint."""

import logging
import math
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.config import TRAINING_DEFAULTS
from src.training.metrics import MetricsCalculator

logger = logging.getLogger(__name__)

__all__ = ["NonFiniteTrainingError", "Trainer"]


class NonFiniteTrainingError(RuntimeError):
    """Se lanza cuando el entrenamiento entra en un estado no finito."""


class Trainer:
    """Trainer genérico para clasificación tabular (extensible a grafos).

    Bucle train/val con early stopping sobre una métrica de validación,
    guardado de checkpoints y logging por época.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: nn.Module,
        optimizer: Optimizer,
        metrics: MetricsCalculator,
        device: torch.device,
        config: dict[str, Any] | None = None,
        scheduler: LRScheduler | None = None,
    ) -> None:
        self.config = {**TRAINING_DEFAULTS, **(config or {})}
        self.patience: int = int(self.config["patience"])
        self.monitor_metric: str = str(self.config["monitor_metric"])
        self.checkpoint_dir = self.config["checkpoint_dir"]
        raw_max_grad_norm = self.config.get("max_grad_norm")
        self.max_grad_norm: float | None = (
            None if raw_max_grad_norm is None else float(raw_max_grad_norm)
        )
        self.fail_on_nonfinite: bool = bool(
            self.config.get("fail_on_nonfinite", False)
        )
        if self.max_grad_norm is not None and self.max_grad_norm <= 0.0:
            raise ValueError(
                f"max_grad_norm debe ser > 0 cuando se establece, recibido {self.max_grad_norm}"
            )

        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn.to(device)
        self.optimizer = optimizer
        self.metrics = metrics
        self.device = device
        self.scheduler = scheduler

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self._best_metric: float = float("-inf")
        self._patience_counter: int = 0
        self._best_epoch: int = -1

    def train_epoch(self) -> float:
        """Una época completa de entrenamiento; devuelve la loss promedio."""
        self.model.train()
        total_loss = torch.tensor(0.0, device=self.device)
        n_batches = 0

        for features, labels in self.train_loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(features)
            loss = self.loss_fn(logits, labels)
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.max_grad_norm,
                )
            self.optimizer.step()

            total_loss += loss.detach()
            n_batches += 1

        return (total_loss / n_batches).item()

    def evaluate(self, loader: DataLoader) -> dict:
        """Evalúa el modelo sobre un DataLoader y devuelve las métricas."""
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for features, labels in loader:
                features = features.to(self.device)
                logits = self.model(features)
                preds = logits.argmax(dim=1)

                all_preds.append(preds)
                all_labels.append(labels)

        y_true = torch.cat(all_labels).cpu()
        y_pred = torch.cat(all_preds).cpu()
        return self.metrics.compute(y_true, y_pred)

    def fit(self, num_epochs: int) -> list[dict]:
        """Entrena con early stopping; devuelve la historia por época."""
        if num_epochs < 1:
            raise ValueError(f"num_epochs debe ser >= 1, recibido {num_epochs}")

        history: list[dict] = []
        self._best_metric = float("-inf")
        self._patience_counter = 0
        self._best_epoch = -1

        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch()
            val_metrics = self.evaluate(self.val_loader)

            record = {"epoch": epoch, "train_loss": train_loss}
            for k, v in val_metrics.items():
                record[f"val_{k}"] = v
            self._on_epoch_end(epoch, record)
            metric_value = record[self.monitor_metric]

            self._handle_nonfinite(epoch, train_loss, metric_value)

            logger.info(
                "Epoch %d/%d — train_loss=%.4f %s=%.4f",
                epoch, num_epochs, train_loss, self.monitor_metric, metric_value,
            )

            history.append(record)

            if self.scheduler is not None and math.isfinite(metric_value):
                self.scheduler.step(metric_value)
            elif self.scheduler is not None:
                logger.warning(
                    "Epoch %d: se omite scheduler.step porque %s no es finito",
                    epoch,
                    self.monitor_metric,
                )

            if metric_value > self._best_metric:
                self._best_metric = metric_value
                self._best_epoch = epoch
                self._patience_counter = 0
                self._save_checkpoint(epoch, metric_value)
            else:
                self._patience_counter += 1
                if self._patience_counter >= self.patience:
                    logger.info(
                        "Early stopping en epoch %d (mejor=%d, %s=%.4f)",
                        epoch, self._best_epoch, self.monitor_metric, self._best_metric,
                    )
                    break

        return history

    def _handle_nonfinite(
        self,
        epoch: int,
        train_loss: float,
        metric_value: float,
    ) -> None:
        """Warning o fallo cuando el estado del entrenamiento no es finito."""
        nonfinite_fields: list[str] = []
        if not math.isfinite(train_loss):
            nonfinite_fields.append(f"train_loss={train_loss}")
        if not math.isfinite(metric_value):
            nonfinite_fields.append(f"{self.monitor_metric}={metric_value}")

        if not nonfinite_fields:
            return

        message = (
            f"Estado de entrenamiento no finito en epoch {epoch}: "
            + ", ".join(nonfinite_fields)
        )
        if self.fail_on_nonfinite:
            raise NonFiniteTrainingError(message)

        logger.warning(message)

    def _on_epoch_end(self, epoch: int, record: dict) -> None:
        """Hook tras métricas y antes del append a la historia."""
        pass

    def _save_checkpoint(self, epoch: int, metric_value: float) -> None:
        """Guarda el checkpoint del mejor modelo en ``checkpoint_dir/best.pt``."""
        path = self.checkpoint_dir / "best.pt"
        state = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epoch": epoch,
            "best_metric_value": metric_value,
            "monitor_metric": self.monitor_metric,
        }
        if self.scheduler is not None:
            state["scheduler_state_dict"] = self.scheduler.state_dict()
        torch.save(state, path)
        logger.debug("Checkpoint guardado: %s (epoch=%d, %s=%.4f)", path, epoch, self.monitor_metric, metric_value)
