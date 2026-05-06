"""LoRA rank sweep: train rank ∈ {8, 16, 32}, log all to MLflow, print comparison.

Usage:
    python scripts/sweep.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.config import TrainingConfig
from src.training.trainer import train as run_train
from src.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


def main():
    configure_logging()
    results: list[dict] = []

    for rank in (8, 16, 32):
        os.environ["LORA_RANK"] = str(rank)
        # alpha=2*rank is standard
        os.environ["LORA_ALPHA"] = str(rank * 2)

        cfg = TrainingConfig()
        run_name = f"sweep-r{rank}"
        log.info("sweep.start", rank=rank)
        t0 = time.time()
        adapter = run_train(cfg, run_name=run_name)
        elapsed = time.time() - t0
        results.append({"rank": rank, "adapter": adapter, "train_seconds": int(elapsed)})
        log.info("sweep.done", rank=rank, elapsed_s=int(elapsed))

    print("\nSweep summary:")
    for r in results:
        print(f"  r={r['rank']}  trained in {r['train_seconds']}s → {r['adapter']}")
    print("\nUse `mlflow ui --backend-store-uri ./experiments/mlruns` to compare.")


if __name__ == "__main__":
    main()
