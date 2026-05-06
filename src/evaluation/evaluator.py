"""Run a model over the test set, generate responses, compute all metrics.

Loadable for: base model, LoRA-adapter model, or merged model.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

import torch
from tqdm import tqdm

from src.training.config import TrainingConfig
from src.data.formatter import render_prompt_only, DEFAULT_INSTRUCTION
from src.evaluation.metrics import compute_rouge, compute_bleu, compute_perplexity, llm_judge_score
from src.logging_setup import get_logger

log = get_logger(__name__)


def load_model_for_eval(
    base_model: str,
    adapter_path: str | None = None,
    use_4bit: bool = True,
    hf_token: str | None = None,
):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.training.model import build_bnb_config

    bnb = build_bnb_config(use_4bit)
    tok = AutoTokenizer.from_pretrained(base_model, token=hf_token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"device_map": "auto", "token": hf_token}
    if bnb is not None:
        kwargs["quantization_config"] = bnb
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if adapter_path and os.path.exists(adapter_path):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
        log.info("eval.adapter_loaded", path=adapter_path)

    model.eval()
    return model, tok


def generate_one(model, tokenizer, instruction: str, user_input: str, max_new_tokens: int = 200) -> str:
    prompt = render_prompt_only(instruction, user_input)
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # greedy for reproducibility
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip().rstrip("</s>").strip()


def evaluate_model(
    model,
    tokenizer,
    test_samples: list[dict],
    use_judge: bool = False,
    max_new_tokens: int = 200,
) -> dict:
    preds, refs, full_texts = [], [], []
    judge_scores: list[int] = []

    for s in tqdm(test_samples, desc="generating"):
        instr = s.get("instruction") or DEFAULT_INSTRUCTION
        try:
            pred = generate_one(model, tokenizer, instr, s["input"], max_new_tokens)
        except Exception as exc:
            log.warning("eval.generate_failed", err=str(exc))
            pred = ""
        ref = s["output"]
        preds.append(pred)
        refs.append(ref)
        full_texts.append(s.get("text") or s["input"] + " " + ref)

        if use_judge:
            sc = llm_judge_score(s["input"], pred)
            if sc is not None:
                judge_scores.append(sc)

    log.info("eval.compute_metrics")
    rouge = compute_rouge(preds, refs)
    bleu = compute_bleu(preds, refs)
    ppl = compute_perplexity(model, tokenizer, full_texts[: min(len(full_texts), 30)])

    metrics = {**rouge, **bleu, "perplexity": ppl}
    if judge_scores:
        metrics["llm_judge_avg"] = sum(judge_scores) / len(judge_scores)
        metrics["llm_judge_n"] = len(judge_scores)

    return {"metrics": metrics, "predictions": preds, "references": refs,
            "judge_scores": judge_scores}


def load_test_set(data_dir: str | Path) -> list[dict]:
    path = Path(data_dir) / "test.jsonl"
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def save_results(results: dict, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log.info("eval.saved", path=str(out_path))


if __name__ == "__main__":
    import sys
    from src.logging_setup import configure_logging

    configure_logging()
    cfg = TrainingConfig()
    adapter = sys.argv[1] if len(sys.argv) > 1 else None

    model, tok = load_model_for_eval(cfg.base_model, adapter_path=adapter, hf_token=cfg.hf_token)
    test_samples = load_test_set(cfg.data_dir)
    res = evaluate_model(model, tok, test_samples, use_judge=bool(os.getenv("GROQ_API_KEY", "").strip()))

    out = Path(cfg.output_dir) / "evaluation_results.json"
    save_results(res, out)
    print(json.dumps(res["metrics"], indent=2))
