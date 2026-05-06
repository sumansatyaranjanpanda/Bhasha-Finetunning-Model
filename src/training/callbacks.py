"""Trainer callbacks — MLflow logging + early stopping convenience."""
from __future__ import annotations

from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.monitoring.mlflow_logger import log_metrics, log_artifact
from src.logging_setup import get_logger

log = get_logger(__name__)


class MLflowCallback(TrainerCallback):
    """Mirrors HF Trainer's loss/eval logs to MLflow."""

    def on_log(self, args: TrainingArguments, state: TrainerState,
               control: TrainerControl, logs: dict[str, Any] | None = None, **kwargs):
        if not logs:
            return
        clean = {k: v for k, v in logs.items() if isinstance(v, (int, float))}
        if clean:
            log_metrics(clean, step=state.global_step)

    def on_epoch_end(self, args, state, control, **kwargs):
        log.info("trainer.epoch_end", epoch=state.epoch, step=state.global_step)
        if state.log_history:
            last = state.log_history[-1]
            train_loss = last.get("loss")
            eval_loss = last.get("eval_loss")
            log.info("trainer.epoch_metrics",
                     epoch=state.epoch, train_loss=train_loss, eval_loss=eval_loss)

    def on_train_end(self, args, state, control, **kwargs):
        log.info("trainer.train_end",
                 best_metric=state.best_metric,
                 best_model_checkpoint=state.best_model_checkpoint,
                 total_steps=state.global_step)
        if state.best_model_checkpoint:
            log_artifact(state.best_model_checkpoint, artifact_path="best_checkpoint")
