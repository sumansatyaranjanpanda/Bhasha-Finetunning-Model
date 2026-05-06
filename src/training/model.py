"""Load Mistral-7B with 4-bit QLoRA + apply LoRA adapters.

Why these choices:
- 4-bit NF4 quantization (QLoRA): stores base weights in 4 bits, dequantizes
  on-the-fly to bf16 for matmuls. Lets a 7B model fit in ~6 GB of GPU
  (or RAM via CPU bnb) so training runs on a 16 GB laptop.
- target_modules q/k/v/o: attention projections — most impactful for task
  adaptation. Higher coverage (incl. MLPs) doubles params with marginal gain.
- rank=16: sweet spot for 7B. 8 underfits language adaptation; 32 doubles
  memory for ~marginal val_loss improvement.
"""
from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.training.config import TrainingConfig
from src.logging_setup import get_logger

log = get_logger(__name__)

DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def build_bnb_config(use_4bit: bool = True) -> BitsAndBytesConfig | None:
    if not use_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )


def load_tokenizer(cfg: TrainingConfig):
    tok = AutoTokenizer.from_pretrained(cfg.base_model, token=cfg.hf_token, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def load_base_model(cfg: TrainingConfig, use_4bit: bool = True):
    bnb = build_bnb_config(use_4bit)
    kwargs: dict[str, Any] = {
        "token": cfg.hf_token,
        "device_map": "auto",
    }
    if bnb is not None:
        kwargs["quantization_config"] = bnb
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    log.info("model.loading", base_model=cfg.base_model, bit_4=use_4bit)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    model.config.use_cache = False  # required when gradient_checkpointing=True
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    return model


def build_lora_config(cfg: TrainingConfig, target_modules: list[str] | None = None) -> LoraConfig:
    return LoraConfig(
        r=cfg.lora_rank,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules or DEFAULT_TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )


def attach_lora(model, lora_cfg: LoraConfig):
    peft_model = get_peft_model(model, lora_cfg)
    n_train, n_total = _count_params(peft_model)
    log.info(
        "model.lora_attached",
        trainable=n_train,
        total=n_total,
        trainable_pct=round(100 * n_train / n_total, 4),
    )
    peft_model.print_trainable_parameters()
    return peft_model


def _count_params(model) -> tuple[int, int]:
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    return n_train, n_total


def build_for_training(cfg: TrainingConfig):
    tok = load_tokenizer(cfg)
    # 4-bit NF4 quantization (QLoRA) requires an NVIDIA CUDA GPU.
    # On CPU-only machines (Ryzen without NVIDIA), fall back to bfloat16 LoRA.
    # bfloat16 7B ≈ 14 GB — fits in 16 GB but is tight. If you hit OOM, set
    # BATCH_SIZE=1 and GRAD_ACCUM_STEPS=16 in .env.
    use_4bit = torch.cuda.is_available()
    if not use_4bit:
        log.warning(
            "model.no_cuda_detected",
            msg="CUDA not available — falling back to bfloat16 LoRA (no 4-bit QLoRA). "
                "Training will be slow. Ensure BATCH_SIZE=1 and GRAD_ACCUM_STEPS=16 in .env.",
        )
    base = load_base_model(cfg, use_4bit=use_4bit)
    lora_cfg = build_lora_config(cfg)
    model = attach_lora(base, lora_cfg)
    return model, tok, lora_cfg
