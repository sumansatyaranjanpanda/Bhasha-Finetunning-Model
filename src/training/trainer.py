"""Run SFT (supervised fine-tuning) with trl.SFTTrainer.

Entry-points:
  - train(cfg) : programmatic
  - python -m src.training.trainer : CLI

Reads train.jsonl / val.jsonl produced by scripts/build_dataset.py.
"""
from __future__ import annotations

import os
from pathlib import Path

from datasets import load_dataset
from transformers import TrainingArguments, EarlyStoppingCallback
from trl import SFTTrainer

from src.training.config import TrainingConfig
from src.training.model import build_for_training
from src.training.callbacks import MLflowCallback
from src.monitoring.mlflow_logger import init_mlflow, start_run, log_params, log_artifact
from src.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


def _load_split(data_dir: str, name: str):
    path = Path(data_dir) / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python scripts/build_dataset.py` first"
        )
    return load_dataset("json", data_files=str(path), split="train")


def build_training_args(cfg: TrainingConfig, run_name: str) -> TrainingArguments:
    out_dir = os.path.join(cfg.output_dir, "checkpoints", run_name)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum_steps,
        warmup_ratio=cfg.warmup_ratio,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=50,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",  # MLflow handled via custom callback
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        seed=cfg.seed,
        run_name=run_name,
    )


def train(cfg: TrainingConfig | None = None, run_name: str | None = None) -> str:
    cfg = cfg or TrainingConfig()
    configure_logging(cfg.log_level, cfg.env)
    run_name = run_name or f"r{cfg.lora_rank}-bs{cfg.effective_batch_size}-lr{cfg.learning_rate:.0e}"

    init_mlflow(cfg.mlflow_tracking_uri, cfg.experiment_name)

    log.info("trainer.start", run_name=run_name, **{k: v for k, v in cfg.to_dict().items()
                                                     if isinstance(v, (str, int, float))})

    model, tokenizer, lora_cfg = build_for_training(cfg)

    train_ds = _load_split(cfg.data_dir, "train")
    val_ds = _load_split(cfg.data_dir, "val")

    args = build_training_args(cfg, run_name)

    with start_run(run_name=run_name, tags={"base_model": cfg.base_model,
                                            "dataset_size": str(len(train_ds))}):
        log_params(cfg.to_dict())

        trainer = SFTTrainer(
            model=model,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            peft_config=lora_cfg,
            dataset_text_field="text",
            max_seq_length=cfg.max_seq_length,
            tokenizer=tokenizer,
            args=args,
            packing=False,
            callbacks=[MLflowCallback(), EarlyStoppingCallback(early_stopping_patience=3)],
        )

        trainer.train()

        final_dir = os.path.join(cfg.output_dir, "checkpoints", f"{run_name}-final")
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)
        log_artifact(final_dir, artifact_path="final_adapter")
        log.info("trainer.done", final_dir=final_dir,
                 best_checkpoint=trainer.state.best_model_checkpoint)
        return final_dir


if __name__ == "__main__":
    train()
