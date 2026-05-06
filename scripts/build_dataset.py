"""End-to-end dataset build: collect → clean → format → split.

Usage:
    python scripts/build_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.logging_setup import configure_logging, get_logger
from src.data.collector import collect_all
from src.data.cleaner import clean_dataset
from src.data.formatter import format_sample
from src.data.splitter import stratified_split, write_splits

log = get_logger(__name__)


def main():
    configure_logging()
    data_dir = ROOT / "data"
    raw_path = data_dir / "raw" / "all.jsonl"
    clean_path = data_dir / "processed" / "clean.jsonl"
    formatted_path = data_dir / "processed" / "formatted.jsonl"

    log.info("pipeline.collect.start")
    raw = collect_all()
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        for s in raw:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    log.info("pipeline.collect.done", path=str(raw_path), count=len(raw))

    log.info("pipeline.clean.start")
    cleaned = clean_dataset(raw)
    with open(clean_path, "w", encoding="utf-8") as f:
        for s in cleaned:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    log.info("pipeline.clean.done", path=str(clean_path), count=len(cleaned))

    log.info("pipeline.format.start")
    formatted = []
    skipped = 0
    for s in cleaned:
        try:
            formatted.append(format_sample(s))
        except ValueError:
            skipped += 1
    with open(formatted_path, "w", encoding="utf-8") as f:
        for s in formatted:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    log.info("pipeline.format.done", path=str(formatted_path), count=len(formatted), skipped=skipped)

    log.info("pipeline.split.start")
    train, val, test = stratified_split(formatted)
    write_splits(train, val, test, data_dir)
    log.info("pipeline.split.done",
             train=len(train), val=len(val), test=len(test))

    print(f"\nTotal samples: {len(formatted)}")
    print(f"  train: {len(train)}")
    print(f"  val:   {len(val)}")
    print(f"  test:  {len(test)}")
    if len(train) < 400 or len(val) < 50 or len(test) < 50:
        print("\nWARNING: target counts not met. Consider enabling Groq/Bitext sources.")


if __name__ == "__main__":
    main()
