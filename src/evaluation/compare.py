"""Side-by-side comparison: base vs fine-tuned model.

Includes:
  - per-metric comparison table
  - bootstrap CI for win rate
  - LLM-as-judge A/B win rate
  - JSON dump for the dashboard
"""
from __future__ import annotations

import json
import random
import statistics
from pathlib import Path
from typing import Any

from src.training.config import TrainingConfig
from src.evaluation.evaluator import (
    load_model_for_eval, evaluate_model, load_test_set, save_results,
)
from src.evaluation.metrics import llm_judge_score
from src.monitoring.mlflow_logger import init_mlflow, start_run, log_metrics, log_artifact
from src.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


def _pct_diff(new: float, old: float) -> float:
    if old == 0:
        return float("inf") if new else 0.0
    return 100.0 * (new - old) / old


def build_comparison_table(base: dict, fine: dict) -> list[dict]:
    rows = []
    keys = ["rouge_rougeL", "rouge_rouge1", "rouge_rouge2", "bleu", "perplexity", "llm_judge_avg"]
    for k in keys:
        b = base["metrics"].get(k)
        f = fine["metrics"].get(k)
        if b is None or f is None:
            continue
        rows.append({
            "metric": k,
            "base": round(b, 4),
            "fine_tuned": round(f, 4),
            "delta_pct": round(_pct_diff(f, b), 2),
            # For perplexity, lower is better — invert "regression" sense in display.
            "improved": (f > b) if k != "perplexity" else (f < b),
        })
    return rows


def print_table(rows: list[dict]) -> None:
    print(f"\n{'Metric':<25} {'Base':>10} {'Fine-tuned':>12} {'Δ%':>10} {'Improved':>10}")
    print("-" * 70)
    for r in rows:
        marker = "✓" if r["improved"] else "✗"
        print(f"{r['metric']:<25} {r['base']:>10.4f} {r['fine_tuned']:>12.4f} "
              f"{r['delta_pct']:>9.2f}% {marker:>10}")


def ab_test_win_rate(base_preds: list[str], fine_preds: list[str], inputs: list[str],
                     bootstrap_iters: int = 1000) -> dict[str, float]:
    """LLM-judge A/B. For each input, the higher-scored response wins.
    Bootstrap a 95% CI for win rate."""
    wins, ties, losses = 0, 0, 0
    pair_results: list[int] = []  # 1=fine wins, 0=tie, -1=base wins
    for inp, b, f in zip(inputs, base_preds, fine_preds):
        sb = llm_judge_score(inp, b)
        sf = llm_judge_score(inp, f)
        if sb is None or sf is None:
            continue
        if sf > sb:
            wins += 1; pair_results.append(1)
        elif sf < sb:
            losses += 1; pair_results.append(-1)
        else:
            ties += 1; pair_results.append(0)

    n = len(pair_results)
    win_rate = wins / n if n else 0.0
    if n < 5:
        return {"win_rate": win_rate, "wins": wins, "ties": ties, "losses": losses, "n": n,
                "ci_low": 0.0, "ci_high": 0.0}

    rng = random.Random(0)
    samples = []
    for _ in range(bootstrap_iters):
        sample = [rng.choice(pair_results) for _ in range(n)]
        samples.append(sum(1 for v in sample if v == 1) / n)
    samples.sort()
    return {
        "win_rate": win_rate,
        "wins": wins, "ties": ties, "losses": losses, "n": n,
        "ci_low": samples[int(0.025 * len(samples))],
        "ci_high": samples[int(0.975 * len(samples))],
    }


def run_comparison(adapter_path: str, output_path: str | None = None) -> dict[str, Any]:
    configure_logging()
    cfg = TrainingConfig()
    init_mlflow(cfg.mlflow_tracking_uri, cfg.experiment_name)

    test_samples = load_test_set(cfg.data_dir)
    inputs = [s["input"] for s in test_samples]

    log.info("compare.eval_base")
    base_model, base_tok = load_model_for_eval(cfg.base_model, adapter_path=None,
                                               hf_token=cfg.hf_token)
    base = evaluate_model(base_model, base_tok, test_samples, use_judge=True)
    del base_model, base_tok

    log.info("compare.eval_fine")
    fine_model, fine_tok = load_model_for_eval(cfg.base_model, adapter_path=adapter_path,
                                               hf_token=cfg.hf_token)
    fine = evaluate_model(fine_model, fine_tok, test_samples, use_judge=True)

    table = build_comparison_table(base, fine)
    ab = ab_test_win_rate(base["predictions"], fine["predictions"], inputs)

    print_table(table)
    print(f"\nA/B win rate: {ab['win_rate']:.1%}  "
          f"(95% CI: [{ab['ci_low']:.1%}, {ab['ci_high']:.1%}], n={ab['n']})")

    out = {
        "table": table,
        "ab_test": ab,
        "base_metrics": base["metrics"],
        "fine_metrics": fine["metrics"],
        "samples": [
            {"input": inp, "base": b, "fine_tuned": f}
            for inp, b, f in zip(inputs[:10], base["predictions"][:10], fine["predictions"][:10])
        ],
    }

    output_path = output_path or str(Path(cfg.output_dir) / "comparison_results.json")
    save_results(out, output_path)

    with start_run(run_name="ab-comparison"):
        flat = {}
        for r in table:
            flat[f"base_{r['metric']}"] = r["base"]
            flat[f"fine_{r['metric']}"] = r["fine_tuned"]
            flat[f"delta_pct_{r['metric']}"] = r["delta_pct"]
        flat["ab_win_rate"] = ab["win_rate"]
        flat["ab_n"] = ab["n"]
        log_metrics({k: float(v) for k, v in flat.items() if isinstance(v, (int, float))})
        log_artifact(output_path)

    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python -m src.evaluation.compare <adapter_or_final_dir>")
        sys.exit(1)
    run_comparison(sys.argv[1])
