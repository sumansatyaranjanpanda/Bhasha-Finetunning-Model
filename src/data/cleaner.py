"""Clean + normalize raw samples.

Removes: duplicates (fuzzy), too-short outputs, HTML, URLs, emojis, encoding noise.
Normalizes: unicode (NFC), whitespace.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

from rapidfuzz import fuzz

from src.logging_setup import get_logger

log = get_logger(__name__)

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOJI_RE = re.compile(
    "[" "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002700-\U000027BF"
        "\U0001F900-\U0001F9FF"
        "\U00002600-\U000026FF"
    "]+", flags=re.UNICODE,
)
_WS_RE = re.compile(r"\s+")

MIN_OUTPUT_CHARS = 20
MIN_INPUT_CHARS = 5
DUP_THRESHOLD = 97  # rapidfuzz returns 0..100; only dedupe near-identical pairs


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = unicodedata.normalize("NFC", str(s))
    s = _HTML_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _EMOJI_RE.sub("", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def clean_sample(s: dict) -> dict | None:
    inp = normalize_text(s.get("input", ""))
    out = normalize_text(s.get("output", ""))
    if len(inp) < MIN_INPUT_CHARS or len(out) < MIN_OUTPUT_CHARS:
        return None
    cleaned = dict(s)
    cleaned["input"] = inp
    cleaned["output"] = out
    return cleaned


def dedupe(samples: list[dict], threshold: int = DUP_THRESHOLD, fuzzy: bool = False) -> list[dict]:
    """Dedupe samples on (input + output).

    By default uses *exact* match — appropriate for templated/synthetic data
    where two samples with different slot values are legitimate variations.
    Pass fuzzy=True to also collapse near-duplicate phrasings (use for
    free-text scraped data where humans rephrase the same complaint).
    """
    kept: list[dict] = []
    seen_exact: set[str] = set()
    seen_keys: list[str] = []
    for s in samples:
        key = (s.get("input", "") + " || " + s.get("output", "")).lower()
        if key in seen_exact:
            continue
        if fuzzy:
            is_dup = any(fuzz.ratio(key, k) >= threshold for k in seen_keys)
            if is_dup:
                continue
        kept.append(s)
        seen_exact.add(key)
        seen_keys.append(key)
    return kept


def clean_dataset(samples: Iterable[dict]) -> list[dict]:
    raw = list(samples)
    cleaned = [c for c in (clean_sample(s) for s in raw) if c is not None]
    deduped = dedupe(cleaned)
    log.info(
        "cleaner.summary",
        raw=len(raw),
        after_clean=len(cleaned),
        after_dedupe=len(deduped),
        dropped=len(raw) - len(deduped),
    )
    return deduped


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) != 3:
        print("usage: python -m src.data.cleaner <in.jsonl> <out.jsonl>")
        sys.exit(1)

    src, dst = sys.argv[1], sys.argv[2]
    samples = []
    with open(src, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    cleaned = clean_dataset(samples)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        for s in cleaned:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"wrote {len(cleaned)} samples to {dst}")
