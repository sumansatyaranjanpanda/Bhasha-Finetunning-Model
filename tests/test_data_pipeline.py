"""Pipeline tests that don't need GPU/model. Run: pytest -q tests/"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.cleaner import normalize_text, clean_dataset, clean_sample, dedupe
from src.data.formatter import format_sample, render_mistral, render_prompt_only
from src.data.splitter import stratified_split
from src.data.seed import generate_seed, CATEGORIES, LANGUAGES


def test_normalize_strips_html_urls_emojis():
    s = "Hi <b>there</b> 😀 https://x.com/foo  bye"
    out = normalize_text(s)
    assert "<b>" not in out and "https" not in out and "😀" not in out
    assert "Hi" in out and "bye" in out


def test_clean_sample_drops_short_outputs():
    assert clean_sample({"input": "hi", "output": "ok", "category": "x", "language": "en"}) is None
    good = {"input": "Where is my order?", "output": "Order is on its way and arriving tomorrow.", "category": "x", "language": "en"}
    assert clean_sample(good) is not None


def test_dedupe_exact_only_keeps_template_variations():
    a = {"input": "Order A12345 status?", "output": "It is in transit, arriving tomorrow."}
    b = {"input": "Order B98712 status?", "output": "It is in transit, arriving tomorrow."}
    c = {"input": "Order A12345 status?", "output": "It is in transit, arriving tomorrow."}  # exact dup of a
    out = dedupe([a, b, c], fuzzy=False)
    assert len(out) == 2  # a + b kept, c dropped


def test_render_mistral_includes_inst_tags():
    out = render_mistral("be helpful", "hello", "world")
    assert "[INST]" in out and "[/INST]" in out and "</s>" in out


def test_format_sample_required_fields():
    base = {"input": "hi there friend", "output": "hello back to you", "language": "english", "category": "general_inquiry"}
    out = format_sample(base)
    assert "text" in out and "[INST]" in out["text"]


def test_format_sample_missing_input_raises():
    with pytest.raises(ValueError):
        format_sample({"output": "hello", "language": "en", "category": "x"})


def test_seed_dataset_generates_all_categories():
    samples = list(generate_seed(samples_per_combo=5))
    cats = {s["category"] for s in samples}
    langs = {s["language"] for s in samples}
    assert set(CATEGORIES).issubset(cats)
    assert set(LANGUAGES).issubset(langs)


def test_stratified_split_no_overlap():
    seeds = list(generate_seed(samples_per_combo=20))
    cleaned = clean_dataset(seeds)
    train, val, test = stratified_split(cleaned)
    train_keys = {(s["input"], s["output"]) for s in train}
    val_keys = {(s["input"], s["output"]) for s in val}
    test_keys = {(s["input"], s["output"]) for s in test}
    assert not (train_keys & val_keys)
    assert not (train_keys & test_keys)
    assert not (val_keys & test_keys)


def test_render_prompt_only_no_response_or_close():
    p = render_prompt_only("be helpful", "hello")
    assert "[/INST]" in p
    assert "</s>" not in p
