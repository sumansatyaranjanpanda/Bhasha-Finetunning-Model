"""Convert clean samples to Mistral instruction-tuning format.

Output schema (one JSON object per line):
{
  instruction, input, output, language, category, sentiment, text
}
"text" is the fully-rendered Mistral prompt:
  <s>[INST] {instruction}\n\n{input} [/INST] {output} </s>

This `text` field is what trl.SFTTrainer consumes via dataset_text_field="text".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

DEFAULT_INSTRUCTION = (
    "You are a helpful Indian customer support agent. "
    "Respond politely in the SAME language the customer used "
    "(Hindi, English, or Hinglish). Be concise and actionable."
)

REQUIRED_FIELDS = ("input", "output", "language", "category")


def render_mistral(instruction: str, user_input: str, output: str) -> str:
    return f"<s>[INST] {instruction.strip()}\n\n{user_input.strip()} [/INST] {output.strip()} </s>"


def render_prompt_only(instruction: str, user_input: str) -> str:
    """Inference-time prompt (no output, no closing tag)."""
    return f"<s>[INST] {instruction.strip()}\n\n{user_input.strip()} [/INST]"


def format_sample(sample: dict, instruction: str | None = None) -> dict:
    for f in REQUIRED_FIELDS:
        if f not in sample or not str(sample[f]).strip():
            raise ValueError(f"sample missing required field: {f}")

    instr = instruction or sample.get("instruction") or DEFAULT_INSTRUCTION
    text = render_mistral(instr, sample["input"], sample["output"])

    return {
        "instruction": instr,
        "input": sample["input"],
        "output": sample["output"],
        "language": sample["language"],
        "category": sample["category"],
        "sentiment": sample.get("sentiment", "neutral"),
        "text": text,
    }


def format_dataset(samples: Iterable[dict], out_path: str | Path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for s in samples:
            formatted = format_sample(s)
            f.write(json.dumps(formatted, ensure_ascii=False) + "\n")
            n += 1
    return n


def load_jsonl(path: str | Path) -> list[dict]:
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def write_jsonl(samples: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
            n += 1
    return n
