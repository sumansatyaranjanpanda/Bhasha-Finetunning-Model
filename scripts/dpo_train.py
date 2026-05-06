"""Direct Preference Optimization training on top of the SFT-fine-tuned model.

Pipeline:
  1. For each of N best training prompts, generate 2 responses (T=0.1 and T=0.9)
     using the SFT-fine-tuned model.
  2. Score both with Groq (LLM-as-judge). Higher score = chosen, lower = rejected.
  3. Train DPOTrainer for 1 epoch with beta=0.1, lr=5e-5.

Usage:
    python scripts/dpo_train.py <sft_adapter_dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.config import TrainingConfig
from src.evaluation.metrics import llm_judge_score
from src.evaluation.evaluator import load_model_for_eval, generate_one
from src.data.formatter import DEFAULT_INSTRUCTION
from src.monitoring.mlflow_logger import init_mlflow, start_run, log_params, log_metrics, log_artifact
from src.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


def build_pref_dataset(sft_adapter: str, n_samples: int = 100) -> list[dict]:
    cfg = TrainingConfig()
    train_path = Path(cfg.data_dir) / "train.jsonl"
    with open(train_path, encoding="utf-8") as f:
        all_train = [json.loads(l) for l in f if l.strip()]
    samples = all_train[:n_samples]

    log.info("dpo.load_sft_model", adapter=sft_adapter)
    model, tok = load_model_for_eval(cfg.base_model, adapter_path=sft_adapter, hf_token=cfg.hf_token)

    pref_data = []
    for s in samples:
        try:
            resp_low = generate_one(model, tok, s.get("instruction") or DEFAULT_INSTRUCTION, s["input"])
            # crude T-control via temperature on a fresh call
            import torch
            prompt = f"<s>[INST] {s.get('instruction') or DEFAULT_INSTRUCTION}\n\n{s['input']} [/INST] "
            ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                out = model.generate(**ids, max_new_tokens=200, do_sample=True, temperature=0.9,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            resp_high = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        except Exception as exc:
            log.warning("dpo.generate_failed", err=str(exc))
            continue

        sa = llm_judge_score(s["input"], resp_low) or 0
        sb = llm_judge_score(s["input"], resp_high) or 0
        if sa == sb:
            continue  # nothing to learn
        chosen, rejected = (resp_low, resp_high) if sa > sb else (resp_high, resp_low)

        pref_data.append({
            "prompt": prompt,
            "chosen": chosen + " </s>",
            "rejected": rejected + " </s>",
        })

    log.info("dpo.pref_dataset_built", n=len(pref_data))
    return pref_data


def train_dpo(sft_adapter: str, out_dir: str | None = None) -> str:
    configure_logging()
    cfg = TrainingConfig()
    out_dir = out_dir or os.path.join(cfg.output_dir, "dpo_adapter")

    pref_data = build_pref_dataset(sft_adapter)
    if len(pref_data) < 10:
        raise RuntimeError(
            f"Only {len(pref_data)} preference pairs built — need >=10. "
            "Set GROQ_API_KEY so the LLM judge can score responses."
        )

    pref_path = Path(cfg.data_dir) / "dpo_pairs.jsonl"
    with open(pref_path, "w", encoding="utf-8") as f:
        for r in pref_data:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from datasets import load_dataset
    from trl import DPOTrainer
    from transformers import TrainingArguments
    from src.training.model import build_for_training

    log.info("dpo.load_model_for_dpo")
    model, tok, lora_cfg = build_for_training(cfg)

    ds = load_dataset("json", data_files=str(pref_path), split="train")
    args = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        learning_rate=5e-5,
        bf16=True,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
    )

    init_mlflow(cfg.mlflow_tracking_uri, cfg.experiment_name)
    with start_run(run_name="dpo"):
        log_params({"dpo_beta": 0.1, "dpo_lr": 5e-5, "n_pairs": len(pref_data)})
        trainer = DPOTrainer(
            model=model,
            ref_model=None,  # PEFT: ref is the frozen base
            beta=0.1,
            train_dataset=ds,
            tokenizer=tok,
            args=args,
            max_length=cfg.max_seq_length,
            max_prompt_length=cfg.max_seq_length // 2,
            peft_config=lora_cfg,
        )
        trainer.train()
        trainer.save_model(out_dir)
        tok.save_pretrained(out_dir)
        log_artifact(out_dir, artifact_path="dpo_adapter")

    log.info("dpo.done", out_dir=out_dir)
    return out_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sft_adapter")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    train_dpo(args.sft_adapter, args.out)
