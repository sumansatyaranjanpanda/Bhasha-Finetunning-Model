"""PyTorch Dataset for Mistral instruction tuning with label masking.

Critical detail: tokens belonging to the [INST] block (instruction + user input)
are masked with -100 in `labels`, so loss is computed ONLY on the assistant
response. Without this, the model learns to copy the prompt instead of generate
the response.

You can plug this into trl.SFTTrainer either via `dataset_text_field="text"`
(simpler, no custom dataset needed — SFTTrainer handles tokenization+masking)
or by using BhashaDataset directly with the standard HF Trainer.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.data.formatter import render_mistral
from src.logging_setup import get_logger

log = get_logger(__name__)

IGNORE_INDEX = -100


class BhashaDataset(Dataset):
    def __init__(self, jsonl_path: str | Path, tokenizer, max_length: int = 512):
        self.path = Path(jsonl_path)
        self.tokenizer = tokenizer
        self.max_length = max_length

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        self.samples: list[dict] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.samples.append(json.loads(line))

        log.info("dataset.loaded", path=str(self.path), count=len(self.samples))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]

        # Build prompt (everything before the response) and full text.
        prompt = (
            f"<s>[INST] {s['instruction'].strip()}\n\n{s['input'].strip()} [/INST] "
        )
        response = f"{s['output'].strip()} </s>"
        full = prompt + response

        full_ids = self.tokenizer(
            full,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]

        prompt_ids = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]

        attention_mask = torch.ones_like(full_ids)
        labels = full_ids.clone()
        # Mask out the prompt portion: model should only learn the response.
        labels[: len(prompt_ids)] = IGNORE_INDEX

        return {
            "input_ids": full_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def collate_fn_factory(tokenizer):
    """Right-pad a batch to its longest sample. Pad input_ids and attention_mask
    with 0/pad_id; pad labels with IGNORE_INDEX so they don't contribute to loss."""
    pad_id = tokenizer.pad_token_id

    def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(b["input_ids"].size(0) for b in batch)

        def pad(t: torch.Tensor, fill: int) -> torch.Tensor:
            pad_len = max_len - t.size(0)
            if pad_len <= 0:
                return t
            return torch.cat([t, torch.full((pad_len,), fill, dtype=t.dtype)])

        return {
            "input_ids": torch.stack([pad(b["input_ids"], pad_id) for b in batch]),
            "attention_mask": torch.stack([pad(b["attention_mask"], 0) for b in batch]),
            "labels": torch.stack([pad(b["labels"], IGNORE_INDEX) for b in batch]),
        }

    return collate


if __name__ == "__main__":
    """Smoke-test: load the dataset and decode one sample to verify masking."""
    from transformers import AutoTokenizer
    from src.training.config import TrainingConfig
    from src.logging_setup import configure_logging

    configure_logging()
    cfg = TrainingConfig()
    tok = AutoTokenizer.from_pretrained(cfg.base_model, token=cfg.hf_token)

    ds = BhashaDataset(Path(cfg.data_dir) / "train.jsonl", tok, cfg.max_seq_length)
    sample = ds[0]
    print("input_ids shape:", sample["input_ids"].shape)
    print("labels shape:   ", sample["labels"].shape)
    assert sample["input_ids"].shape == sample["labels"].shape

    non_masked = sample["labels"][sample["labels"] != IGNORE_INDEX]
    print("\nFull prompt+response:\n", tok.decode(sample["input_ids"]))
    print("\nModel learns to predict (non-masked tokens only):\n", tok.decode(non_masked))
