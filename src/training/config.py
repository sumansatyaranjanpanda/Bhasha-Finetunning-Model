"""Centralized training config. Every hyperparameter lives here.

Loaded from env vars (.env) with sane defaults. Validated on construction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()


_ALLOWED_LORA_RANKS = {8, 16, 32, 64}


def _env(key: str, default: Any = None, cast=None):
    raw = os.getenv(key, default)
    if raw is None:
        return None
    if cast is None or isinstance(raw, cast):
        return raw
    try:
        if cast is bool:
            return str(raw).lower() in {"1", "true", "yes", "on"}
        return cast(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"env var {key}={raw!r} cannot be cast to {cast.__name__}") from exc


@dataclass
class TrainingConfig:
    # Model
    base_model: str = field(default_factory=lambda: _env("BASE_MODEL", "mistralai/Mistral-7B-Instruct-v0.3"))
    hf_token: str | None = field(default_factory=lambda: _env("HF_TOKEN"))

    # Paths
    output_dir: str = field(default_factory=lambda: _env("OUTPUT_DIR", "./outputs"))
    data_dir: str = field(default_factory=lambda: _env("DATA_DIR", "./data"))
    experiments_dir: str = field(default_factory=lambda: _env("EXPERIMENTS_DIR", "./experiments"))
    mlflow_tracking_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", "./experiments/mlruns"))

    # Tokenizer / sequence
    max_seq_length: int = field(default_factory=lambda: _env("MAX_SEQ_LENGTH", 512, int))

    # Optimization
    batch_size: int = field(default_factory=lambda: _env("BATCH_SIZE", 2, int))
    grad_accum_steps: int = field(default_factory=lambda: _env("GRAD_ACCUM_STEPS", 8, int))
    learning_rate: float = field(default_factory=lambda: _env("LEARNING_RATE", 2e-4, float))
    num_epochs: int = field(default_factory=lambda: _env("NUM_EPOCHS", 3, int))
    warmup_ratio: float = field(default_factory=lambda: _env("WARMUP_RATIO", 0.03, float))
    weight_decay: float = field(default_factory=lambda: _env("WEIGHT_DECAY", 0.0, float))

    # LoRA
    lora_rank: int = field(default_factory=lambda: _env("LORA_RANK", 16, int))
    lora_alpha: int = field(default_factory=lambda: _env("LORA_ALPHA", 32, int))
    lora_dropout: float = field(default_factory=lambda: _env("LORA_DROPOUT", 0.05, float))

    # Misc
    seed: int = field(default_factory=lambda: _env("SEED", 42, int))
    experiment_name: str = field(default_factory=lambda: _env("EXPERIMENT_NAME", "bhasha"))
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    env: str = field(default_factory=lambda: _env("ENV", "dev"))

    def __post_init__(self) -> None:
        if not self.base_model:
            raise ValueError("BASE_MODEL is required")
        if self.lora_rank not in _ALLOWED_LORA_RANKS:
            raise ValueError(
                f"LORA_RANK must be in {_ALLOWED_LORA_RANKS}, got {self.lora_rank}"
            )
        if self.max_seq_length <= 0:
            raise ValueError("MAX_SEQ_LENGTH must be > 0")
        if self.batch_size <= 0:
            raise ValueError("BATCH_SIZE must be > 0")
        if self.num_epochs <= 0:
            raise ValueError("NUM_EPOCHS must be > 0")
        if not 0.0 < self.learning_rate < 1.0:
            raise ValueError("LEARNING_RATE must be in (0, 1)")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("WARMUP_RATIO must be in [0, 1)")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("LORA_DROPOUT must be in [0, 1)")

        for d in (self.output_dir, self.data_dir, self.experiments_dir,
                  os.path.join(self.output_dir, "checkpoints"),
                  os.path.join(self.output_dir, "final_adapter"),
                  os.path.join(self.output_dir, "gguf"),
                  os.path.join(self.data_dir, "raw"),
                  os.path.join(self.data_dir, "processed")):
            Path(d).mkdir(parents=True, exist_ok=True)

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("hf_token", None)  # never log secrets
        d["effective_batch_size"] = self.effective_batch_size
        return d


if __name__ == "__main__":
    cfg = TrainingConfig()
    import json
    print(json.dumps(cfg.to_dict(), indent=2, default=str))
