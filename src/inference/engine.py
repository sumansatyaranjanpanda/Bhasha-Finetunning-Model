"""GGUF-backed inference engine via llama-cpp-python.

Falls back to a transformers-based path if a GGUF model isn't available
(useful for testing without conversion).
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Iterable

from src.data.formatter import render_prompt_only, DEFAULT_INSTRUCTION
from src.logging_setup import get_logger

log = get_logger(__name__)


class BhashaInferenceEngine:
    """Singleton-ish loader. Use `BhashaInferenceEngine.instance()`."""

    _lock = threading.Lock()
    _instance: "BhashaInferenceEngine | None" = None

    def __init__(self, model_path: str, n_ctx: int = 1024, n_threads: int = 8):
        self.model_path = model_path
        self.backend = "gguf"
        self.model = None
        self._tok = None
        self._load(n_ctx=n_ctx, n_threads=n_threads)

    @classmethod
    def instance(cls, model_path: str | None = None, **kwargs) -> "BhashaInferenceEngine":
        with cls._lock:
            if cls._instance is None:
                if model_path is None:
                    model_path = os.getenv("GGUF_MODEL_PATH", "outputs/gguf/bhasha-7b-q4.gguf")
                cls._instance = cls(model_path, **kwargs)
        return cls._instance

    def _load(self, n_ctx: int, n_threads: int) -> None:
        if Path(self.model_path).exists():
            try:
                from llama_cpp import Llama
                self.model = Llama(model_path=self.model_path, n_ctx=n_ctx, n_threads=n_threads, verbose=False)
                self.backend = "gguf"
                log.info("engine.loaded", backend=self.backend, path=self.model_path)
                return
            except ImportError:
                log.warning("engine.llama_cpp_missing")
            except Exception as exc:
                log.error("engine.gguf_load_failed", err=str(exc))
        log.warning("engine.fallback_to_transformers")
        self._load_transformers_fallback()

    def _load_transformers_fallback(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        from src.training.config import TrainingConfig

        cfg = TrainingConfig()
        adapter = os.path.join(cfg.output_dir, "final_adapter")
        try:
            model_id = adapter if os.path.exists(os.path.join(adapter, "config.json")) else cfg.base_model
            self._tok = AutoTokenizer.from_pretrained(model_id, token=cfg.hf_token)
            if self._tok.pad_token is None:
                self._tok.pad_token = self._tok.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                token=cfg.hf_token,
            )
            self.backend = "transformers"
            log.info("engine.loaded", backend=self.backend, model_id=model_id)
        except Exception as exc:
            log.error("engine.transformers_load_failed", err=str(exc))
            raise

    def generate(
        self,
        message: str,
        language: str = "english",
        max_tokens: int = 200,
        temperature: float = 0.0,
    ) -> dict:
        instruction = DEFAULT_INSTRUCTION
        prompt = render_prompt_only(instruction, message)

        t0 = time.time()
        if self.backend == "gguf":
            out = self.model(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                stop=["</s>", "[INST]"],
                echo=False,
            )
            text = out["choices"][0]["text"].strip()
            tokens_generated = out["usage"]["completion_tokens"]
        else:
            import torch
            ids = self._tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                out_ids = self.model.generate(
                    **ids,
                    max_new_tokens=max_tokens,
                    do_sample=temperature > 0,
                    temperature=max(temperature, 0.01),
                    pad_token_id=self._tok.pad_token_id,
                    eos_token_id=self._tok.eos_token_id,
                )
            text = self._tok.decode(out_ids[0][ids["input_ids"].shape[1]:],
                                    skip_special_tokens=True).strip()
            tokens_generated = out_ids.shape[1] - ids["input_ids"].shape[1]

        latency_ms = int((time.time() - t0) * 1000)
        log.info("engine.generated", backend=self.backend, language=language,
                 latency_ms=latency_ms, tokens_generated=tokens_generated)
        return {
            "response": text,
            "latency_ms": latency_ms,
            "tokens_generated": int(tokens_generated),
            "backend": self.backend,
        }
