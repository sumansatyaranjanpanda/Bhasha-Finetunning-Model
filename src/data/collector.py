"""Collect raw samples from multiple sources.

Sources (in priority order):
  1. Built-in seed dataset (always works, no internet required).
  2. HuggingFace `Bitext/Bitext-customer-support-llm-chatbot-training-dataset` (English) — optional.
  3. Groq-generated synthetic samples (Hindi/Hinglish) — optional, gated on GROQ_API_KEY.

Each source labels: input, output, language, category, sentiment, source_tag.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from src.data.seed import generate_seed, CATEGORIES
from src.logging_setup import get_logger, configure_logging

log = get_logger(__name__)


# ---- Source 1: seed ----
def collect_seed(samples_per_combo: int = 100) -> list[dict]:
    samples = list(generate_seed(samples_per_combo=samples_per_combo))
    for s in samples:
        s.setdefault("source_tag", "seed")
    log.info("collector.seed.done", count=len(samples))
    return samples


# ---- Source 2: HuggingFace Bitext ----
_BITEXT_INTENT_TO_CATEGORY = {
    "delivery": "delivery_issue",
    "track_order": "order_tracking",
    "delivery_options": "delivery_issue",
    "delivery_period": "delivery_issue",
    "place_order": "general_inquiry",
    "complaint": "product_complaint",
    "review": "product_complaint",
    "get_refund": "refund_request",
    "track_refund": "refund_request",
    "check_refund_policy": "refund_request",
    "payment_issue": "payment_problem",
    "check_payment_methods": "payment_problem",
    "create_account": "account_issue",
    "delete_account": "account_issue",
    "edit_account": "account_issue",
    "recover_password": "account_issue",
    "registration_problems": "account_issue",
    "switch_account": "account_issue",
    "contact_human_agent": "general_inquiry",
    "contact_customer_service": "general_inquiry",
}


def collect_bitext(max_samples: int = 200) -> list[dict]:
    try:
        from datasets import load_dataset
    except ImportError:
        log.warning("collector.bitext.skip", reason="datasets not installed")
        return []
    try:
        ds = load_dataset(
            "Bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            split="train",
        )
    except Exception as exc:  # network, gated, etc.
        log.warning("collector.bitext.skip", reason=str(exc))
        return []

    out: list[dict] = []
    for row in ds:
        intent = row.get("intent", "").lower()
        cat = _BITEXT_INTENT_TO_CATEGORY.get(intent)
        if not cat:
            continue
        out.append({
            "input": str(row.get("instruction", "")),
            "output": str(row.get("response", "")),
            "language": "english",
            "category": cat,
            "sentiment": "neutral",
            "source_tag": "bitext",
        })
        if len(out) >= max_samples:
            break

    log.info("collector.bitext.done", count=len(out))
    return out


# ---- Source 3: Groq-generated synthetic ----
_GROQ_PROMPT_TEMPLATE = """You are generating a labeled customer support training sample.

Category: {category}
Language: {language}   # one of hindi, english, hinglish
Sentiment: {sentiment}

Output STRICTLY this JSON (no prose, no code fences):
{{
  "input": "<realistic Indian customer message in {language}>",
  "output": "<polite, action-oriented support agent reply in {language}, 30-80 words>",
  "category": "{category}",
  "language": "{language}",
  "sentiment": "{sentiment}"
}}"""


def collect_groq(per_category: int = 10) -> list[dict]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.startswith("your_"):
        log.warning("collector.groq.skip", reason="GROQ_API_KEY not set")
        return []
    try:
        from groq import Groq
    except ImportError:
        log.warning("collector.groq.skip", reason="groq sdk not installed")
        return []

    client = Groq(api_key=api_key)
    model = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")

    sentiments = ["frustrated", "neutral", "polite", "angry", "confused"]
    languages = ["hindi", "english", "hinglish"]
    out: list[dict] = []
    for cat in CATEGORIES:
        for i in range(per_category):
            lang = languages[i % len(languages)]
            sent = sentiments[i % len(sentiments)]
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{
                        "role": "user",
                        "content": _GROQ_PROMPT_TEMPLATE.format(
                            category=cat, language=lang, sentiment=sent,
                        ),
                    }],
                    temperature=0.8,
                    max_tokens=400,
                )
                content = resp.choices[0].message.content.strip()
                # tolerate optional markdown fences
                if content.startswith("```"):
                    content = content.split("```")[1]
                    if content.startswith("json"):
                        content = content[4:]
                obj = json.loads(content)
                obj["source_tag"] = "groq"
                obj.setdefault("category", cat)
                obj.setdefault("language", lang)
                obj.setdefault("sentiment", sent)
                if obj.get("input") and obj.get("output"):
                    out.append(obj)
            except Exception as exc:
                log.warning("collector.groq.sample_failed", category=cat, err=str(exc))

    log.info("collector.groq.done", count=len(out))
    return out


# ---- Orchestrator ----
def collect_all(seed_per_combo: int = 100, bitext_max: int = 200, groq_per_cat: int = 10) -> list[dict]:
    out: list[dict] = []
    out.extend(collect_seed(samples_per_combo=seed_per_combo))
    out.extend(collect_bitext(max_samples=bitext_max))
    out.extend(collect_groq(per_category=groq_per_cat))
    log.info("collector.total", count=len(out))
    return out


def write_jsonl(samples: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    return n


if __name__ == "__main__":
    configure_logging()
    out = "data/raw/all.jsonl"
    samples = collect_all()
    n = write_jsonl(samples, out)
    print(f"collected {n} samples → {out}")

    # per-source breakdown
    from collections import Counter
    src = Counter(s.get("source_tag", "?") for s in samples)
    print("by source:", dict(src))
    cat = Counter(s.get("category", "?") for s in samples)
    print("by category:", dict(cat))
    lang = Counter(s.get("language", "?") for s in samples)
    print("by language:", dict(lang))
