"""MLflow setup + thin wrapper around the bits we use."""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

from src.logging_setup import get_logger

log = get_logger(__name__)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return None


def init_mlflow(tracking_uri: str, experiment: str = "bhasha") -> str:
    Path(tracking_uri.replace("file:", "")).mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    log.info("mlflow.initialized", tracking_uri=tracking_uri, experiment=experiment)
    return experiment


@contextmanager
def start_run(run_name: str | None = None, tags: dict | None = None):
    extra_tags = {"git_commit": _git_commit() or "unknown"}
    if tags:
        extra_tags.update(tags)
    with mlflow.start_run(run_name=run_name, tags=extra_tags) as run:
        log.info("mlflow.run_started", run_id=run.info.run_id, run_name=run_name)
        yield run


def log_params(params: dict[str, Any]) -> None:
    safe = {k: v for k, v in params.items() if v is not None and not isinstance(v, (list, dict))}
    mlflow.log_params(safe)


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    mlflow.log_metrics(
        {k: float(v) for k, v in metrics.items() if v is not None},
        step=step,
    )


def log_artifact(path: str, artifact_path: str | None = None) -> None:
    if not os.path.exists(path):
        log.warning("mlflow.artifact_missing", path=path)
        return
    mlflow.log_artifact(path, artifact_path=artifact_path)
