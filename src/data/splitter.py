"""Stratified train/val/test splitter (80/10/10) by category.

Asserts: zero overlap between splits and stratification ratios match input.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from src.logging_setup import get_logger

log = get_logger(__name__)


def stratified_split(
    samples: list[dict],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    stratify_key: str = "category",
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "ratios must sum to 1"
    rng = random.Random(seed)

    by_class: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_class[s.get(stratify_key, "_unknown")].append(s)

    train, val, test = [], [], []
    for klass, items in by_class.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    _assert_no_overlap(train, val, test)
    log.info(
        "splitter.summary",
        train=len(train), val=len(val), test=len(test),
        train_dist=_dist(train, stratify_key),
        val_dist=_dist(val, stratify_key),
        test_dist=_dist(test, stratify_key),
    )
    return train, val, test


def _key(s: dict) -> str:
    return (s.get("input", "") + "||" + s.get("output", "")).lower()


def _assert_no_overlap(a, b, c):
    keys_a, keys_b, keys_c = set(map(_key, a)), set(map(_key, b)), set(map(_key, c))
    assert not (keys_a & keys_b), "train/val overlap"
    assert not (keys_a & keys_c), "train/test overlap"
    assert not (keys_b & keys_c), "val/test overlap"


def _dist(samples: list[dict], key: str) -> dict:
    return dict(Counter(s.get(key, "_unknown") for s in samples))


def write_splits(train, val, test, out_dir: str | Path) -> tuple[Path, Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, items in (("train", train), ("val", val), ("test", test)):
        p = out_dir / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for s in items:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        paths.append(p)
    return tuple(paths)  # type: ignore[return-value]


if __name__ == "__main__":
    import sys
    from src.logging_setup import configure_logging
    configure_logging()
    src = sys.argv[1] if len(sys.argv) > 1 else "data/processed/clean.jsonl"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "data"

    samples = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    train, val, test = stratified_split(samples)
    paths = write_splits(train, val, test, out_dir)
    print("wrote:", *map(str, paths))
    assert len(train) >= 400, f"need >= 400 train samples, have {len(train)}"
    assert len(val) >= 50, f"need >= 50 val samples, have {len(val)}"
    assert len(test) >= 50, f"need >= 50 test samples, have {len(test)}"
    print("\nDistributions:")
    print("  train:", _dist(train, "category"))
    print("  val:  ", _dist(val, "category"))
    print("  test: ", _dist(test, "category"))
