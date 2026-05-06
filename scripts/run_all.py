"""End-to-end pipeline: data → train → evaluate → compare → merge.

This is what you run for a single full experiment. Use scripts/sweep.py for
multi-rank comparisons.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.config import TrainingConfig
from src.logging_setup import configure_logging, get_logger
from scripts.build_dataset import main as build_dataset
from src.training.trainer import train as run_train
from src.evaluation.compare import run_comparison

log = get_logger(__name__)


def main():
    configure_logging()
    cfg = TrainingConfig()

    if not (Path(cfg.data_dir) / "train.jsonl").exists():
        log.info("pipeline.dataset_missing.building")
        build_dataset()
    else:
        log.info("pipeline.dataset_exists.skipping_build")

    final_dir = run_train(cfg)
    log.info("pipeline.train.done", adapter=final_dir)

    log.info("pipeline.compare.start")
    run_comparison(final_dir)

    log.info("pipeline.complete",
             adapter=final_dir,
             next_steps=[
                 "merge: python scripts/merge_adapter.py " + final_dir + " --gguf",
                 "serve: uvicorn src.inference.server:app --port 8080",
             ])


if __name__ == "__main__":
    main()
