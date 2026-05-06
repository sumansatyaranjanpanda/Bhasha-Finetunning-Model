"""Merge LoRA adapter into base weights, save merged model, optionally convert to GGUF.

Usage:
    python scripts/merge_adapter.py <adapter_dir> [--gguf]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.config import TrainingConfig
from src.logging_setup import configure_logging, get_logger

log = get_logger(__name__)


def merge(adapter_dir: str, output_dir: str, hf_token: str | None) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    cfg = TrainingConfig()
    log.info("merge.load_base", base=cfg.base_model)
    base = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        torch_dtype=torch.bfloat16,  # full precision for merging
        device_map="auto",
        token=hf_token,
    )
    log.info("merge.load_adapter", adapter=adapter_dir)
    model = PeftModel.from_pretrained(base, adapter_dir)
    log.info("merge.merging")
    merged = model.merge_and_unload()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg.base_model, token=hf_token).save_pretrained(output_dir)
    log.info("merge.saved", path=output_dir)
    return output_dir


def to_gguf(merged_dir: str, gguf_out: str, quant: str = "q4_k_m") -> str | None:
    """Convert HF weights to GGUF using llama.cpp's converter.

    Requires llama.cpp checked out alongside this repo (or in PATH).
    Falls back to a clear instruction message if not available.
    """
    Path(gguf_out).parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        ROOT / "llama.cpp" / "convert-hf-to-gguf.py",
        ROOT.parent / "llama.cpp" / "convert-hf-to-gguf.py",
        Path(os.path.expanduser("~/llama.cpp/convert-hf-to-gguf.py")),
    ]
    convert = next((p for p in candidates if p.exists()), None)
    if convert is None:
        log.error("gguf.convert_script_missing")
        print("\n[GGUF] llama.cpp/convert-hf-to-gguf.py not found.")
        print("Install: git clone https://github.com/ggerganov/llama.cpp")
        print("Then run:")
        print(f"  python <path>/llama.cpp/convert-hf-to-gguf.py {merged_dir} \\")
        print(f"      --outtype {quant} --outfile {gguf_out}")
        return None
    cmd = [sys.executable, str(convert), merged_dir, "--outtype", quant, "--outfile", gguf_out]
    log.info("gguf.run", cmd=" ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        log.error("gguf.failed", stderr=res.stderr[:2000])
        return None
    log.info("gguf.done", path=gguf_out)
    return gguf_out


def main():
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter_dir")
    parser.add_argument("--out", default=None,
                        help="merged model output dir (default: outputs/final_adapter)")
    parser.add_argument("--gguf", action="store_true", help="also convert merged → GGUF q4_k_m")
    parser.add_argument("--quant", default="q4_k_m")
    args = parser.parse_args()

    cfg = TrainingConfig()
    out_dir = args.out or os.path.join(cfg.output_dir, "final_adapter")
    merged = merge(args.adapter_dir, out_dir, cfg.hf_token)

    if args.gguf:
        gguf_path = os.path.join(cfg.output_dir, "gguf", "bhasha-7b-q4.gguf")
        to_gguf(merged, gguf_path, quant=args.quant)


if __name__ == "__main__":
    main()
