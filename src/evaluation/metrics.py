"""ROUGE, BLEU, perplexity, and LLM-as-judge metrics."""
from __future__ import annotations

import math
import os
from typing import Iterable

import torch

from src.logging_setup import get_logger

log = get_logger(__name__)


def compute_rouge(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Returns dict with rouge1/rouge2/rougeL/rougeLsum f-measure means."""
    import evaluate
    rouge = evaluate.load("rouge")
    scores = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    return {f"rouge_{k}": float(v) for k, v in scores.items()}


def compute_bleu(predictions: list[str], references: list[str]) -> dict[str, float]:
    """BLEU expects each reference as a list (multi-reference). We wrap singletons."""
    import evaluate
    bleu = evaluate.load("bleu")
    # bleu wants references like list[list[str]]
    refs = [[r] for r in references]
    scores = bleu.compute(predictions=predictions, references=refs)
    return {"bleu": float(scores["bleu"]),
            "bleu_precisions_avg": float(sum(scores["precisions"]) / len(scores["precisions"]))}


def compute_perplexity(model, tokenizer, texts: list[str], max_length: int = 512) -> float:
    """Mean perplexity over a list of *full* (prompt+response) strings.

    perplexity = exp(avg cross-entropy loss). Lower = better.
    """
    model.eval()
    losses = []
    with torch.no_grad():
        for text in texts:
            ids = tokenizer(
                text, return_tensors="pt", truncation=True,
                max_length=max_length, add_special_tokens=False,
            ).to(model.device)
            out = model(**ids, labels=ids["input_ids"])
            losses.append(float(out.loss))
    if not losses:
        return float("inf")
    avg = sum(losses) / len(losses)
    return math.exp(min(avg, 20.0))  # clamp to avoid overflow


_JUDGE_PROMPT = """You are an impartial judge of customer support quality.

Customer message:
{user}

Agent response:
{agent}

Rate the agent response on a scale of 1-5:
1 = unhelpful or off-topic
2 = partially helpful but missing key info
3 = adequate
4 = good — addresses the issue clearly with next steps
5 = excellent — empathetic, accurate, actionable, in correct language

Output ONLY the integer 1-5. No explanation, no other text."""


def llm_judge_score(user: str, agent: str, model: str | None = None) -> int | None:
    """Score a single (user, agent) pair via Groq LLM. Returns None if unavailable."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key.startswith("your_"):
        return None
    try:
        from groq import Groq
    except ImportError:
        return None

    client = Groq(api_key=api_key)
    model = model or os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user",
                       "content": _JUDGE_PROMPT.format(user=user, agent=agent)}],
            temperature=0.0,
            max_tokens=4,
        )
        txt = resp.choices[0].message.content.strip()
        # Tolerate leading whitespace, trailing punctuation, etc.
        for ch in txt:
            if ch.isdigit():
                v = int(ch)
                if 1 <= v <= 5:
                    return v
    except Exception as exc:
        log.warning("judge.failed", err=str(exc))
    return None


def llm_judge_batch(pairs: Iterable[tuple[str, str]]) -> list[int | None]:
    return [llm_judge_score(u, a) for u, a in pairs]
