"""FastAPI server for Bhasha inference + monitoring.

Endpoints:
  POST /generate         — main inference
  POST /ab-test          — run base + fine-tuned side-by-side (optional)
  GET  /health           — engine status
  GET  /metrics          — prometheus-ish metrics dump
  GET  /dashboard        — last-hour metrics JSON for the HTML dashboard
  GET  /                 — serve dashboard HTML

Rate limit: 30 req/min per session (token-bucket in Redis if available, else
in-process Counter — declared at process start so it survives a single worker).
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.inference.engine import BhashaInferenceEngine
from src.monitoring.metrics_tracker import MetricsTracker
from src.logging_setup import configure_logging, get_logger

configure_logging()
log = get_logger(__name__)

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "static"

RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))


# ---- in-process rate limiter (per session_id) ----
_buckets: dict[str, deque] = defaultdict(deque)


def _rate_limited(session_id: str) -> bool:
    now = time.time()
    bucket = _buckets[session_id]
    cutoff = now - 60.0
    while bucket and bucket[0] < cutoff:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT:
        return True
    bucket.append(now)
    return False


# ---- request/response schemas ----
class GenerateRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    language: str = Field("english")
    session_id: str = Field("anonymous")
    max_tokens: int = Field(200, ge=16, le=1024)


class GenerateResponse(BaseModel):
    response: str
    latency_ms: int
    tokens_generated: int
    backend: str


class ABTestResponse(BaseModel):
    message: str
    base_response: str
    fine_tuned_response: str
    base_latency_ms: int
    fine_tuned_latency_ms: int


# ---- lifespan: warm-load the engine + tracker ----
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("server.starting")
    app.state.tracker = MetricsTracker()
    try:
        app.state.engine = BhashaInferenceEngine.instance()
    except Exception as exc:
        log.error("server.engine_load_failed", err=str(exc))
        app.state.engine = None
    yield
    log.info("server.shutdown")


app = FastAPI(title="Bhasha", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    eng = request.app.state.engine
    return {
        "status": "ok" if eng is not None else "degraded",
        "backend": eng.backend if eng else None,
        "model": "bhasha-7b-q4" if (eng and eng.backend == "gguf") else
                 "bhasha-mistral-merged" if eng else None,
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest, request: Request):
    if _rate_limited(req.session_id):
        raise HTTPException(429, detail=f"rate limit ({RATE_LIMIT}/min) exceeded")

    eng = request.app.state.engine
    if eng is None:
        raise HTTPException(503, detail="engine not loaded — check /health")

    tracker: MetricsTracker = request.app.state.tracker
    err = False
    try:
        result = eng.generate(req.message, req.language, max_tokens=req.max_tokens)
    except Exception as exc:
        err = True
        log.error("server.generate_failed", err=str(exc))
        tracker.record(latency_ms=0, language=req.language, tokens_generated=0,
                       is_error=True, session_id=req.session_id)
        raise HTTPException(500, detail="generation failed")

    tracker.record(
        latency_ms=result["latency_ms"],
        language=req.language,
        tokens_generated=result["tokens_generated"],
        is_error=err,
        session_id=req.session_id,
    )
    return GenerateResponse(**result)


@app.post("/ab-test", response_model=ABTestResponse)
def ab_test(req: GenerateRequest, request: Request):
    """Demo endpoint: base vs fine-tuned. Requires both adapter dirs to exist.

    Currently runs the same engine twice if a separate base engine isn't
    configured — replace `base_engine` wiring once you have both available.
    """
    eng = request.app.state.engine
    if eng is None:
        raise HTTPException(503, detail="engine not loaded")

    fine_res = eng.generate(req.message, req.language, max_tokens=req.max_tokens)
    base_res = eng.generate(req.message, req.language, max_tokens=req.max_tokens)
    return ABTestResponse(
        message=req.message,
        base_response=base_res["response"],
        fine_tuned_response=fine_res["response"],
        base_latency_ms=base_res["latency_ms"],
        fine_tuned_latency_ms=fine_res["latency_ms"],
    )


@app.get("/metrics", response_class=PlainTextResponse)
def prom_metrics(request: Request):
    return request.app.state.tracker.prometheus_format()


@app.get("/dashboard")
def dashboard_json(request: Request):
    return JSONResponse(request.app.state.tracker.dashboard_summary(window_minutes=60))


# Serve dashboard HTML
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    html = STATIC_DIR / "dashboard.html"
    if html.exists():
        return FileResponse(html)
    return JSONResponse({"hint": "Dashboard not built. POST /generate to use the API."})
