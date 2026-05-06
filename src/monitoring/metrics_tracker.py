"""SQLite-backed production metrics + drift detection."""
from __future__ import annotations

import os
import sqlite3
import statistics
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

from src.logging_setup import get_logger

log = get_logger(__name__)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    session_id TEXT,
    language TEXT,
    latency_ms INTEGER,
    tokens_generated INTEGER,
    is_error INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts);
"""


class MetricsTracker:
    def __init__(self, db_path: str | None = None):
        db_path = db_path or os.getenv("METRICS_DB", "outputs/metrics.db")
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_schema()
        self._counter = 0  # for drift sampling

    def _conn(self):
        c = sqlite3.connect(self.db_path, check_same_thread=False)
        c.execute("PRAGMA journal_mode=WAL")
        return c

    def _init_schema(self):
        with self._conn() as c:
            c.executescript(_SCHEMA)

    def record(self, latency_ms: int, language: str, tokens_generated: int,
               is_error: bool, session_id: str = "anonymous") -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO requests (ts, session_id, language, latency_ms, tokens_generated, is_error) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), session_id, language, latency_ms, tokens_generated, int(is_error)),
            )
        self._counter += 1
        if self._counter % 100 == 0:
            log.info("tracker.checkpoint", total_requests=self._counter)
            self._maybe_alert(latency_ms)

    def _maybe_alert(self, latency_ms: int) -> None:
        s = self.dashboard_summary(window_minutes=60)
        if s["p95_latency_ms"] > 8000:
            log.warning("tracker.alert.high_p95_latency", p95=s["p95_latency_ms"])
        if s["error_rate"] > 0.05:
            log.error("tracker.alert.high_error_rate", rate=s["error_rate"])

    def dashboard_summary(self, window_minutes: int = 60) -> dict[str, Any]:
        cutoff = time.time() - window_minutes * 60
        with self._conn() as c:
            rows = c.execute(
                "SELECT ts, language, latency_ms, tokens_generated, is_error "
                "FROM requests WHERE ts >= ? ORDER BY ts ASC",
                (cutoff,),
            ).fetchall()

        if not rows:
            return {
                "window_minutes": window_minutes,
                "request_count": 0,
                "error_rate": 0.0,
                "p50_latency_ms": 0, "p95_latency_ms": 0, "p99_latency_ms": 0,
                "by_language": {}, "timeseries": [],
            }

        latencies = [r[2] for r in rows if r[4] == 0]
        errors = sum(1 for r in rows if r[4] == 1)
        langs = Counter(r[1] for r in rows)

        # crude per-minute timeseries
        bucket: dict[int, int] = {}
        for r in rows:
            bucket[int(r[0] // 60)] = bucket.get(int(r[0] // 60), 0) + 1
        timeseries = [{"minute_epoch": k * 60, "count": v} for k, v in sorted(bucket.items())]

        return {
            "window_minutes": window_minutes,
            "request_count": len(rows),
            "error_rate": round(errors / len(rows), 4),
            "p50_latency_ms": int(_pctile(latencies, 50)),
            "p95_latency_ms": int(_pctile(latencies, 95)),
            "p99_latency_ms": int(_pctile(latencies, 99)),
            "by_language": dict(langs),
            "timeseries": timeseries,
        }

    def prometheus_format(self) -> str:
        s = self.dashboard_summary(window_minutes=60)
        lines = [
            "# HELP bhasha_requests_total Total requests in last hour",
            "# TYPE bhasha_requests_total counter",
            f"bhasha_requests_total {s['request_count']}",
            "# HELP bhasha_error_rate Error rate (0..1) in last hour",
            "# TYPE bhasha_error_rate gauge",
            f"bhasha_error_rate {s['error_rate']}",
            "# HELP bhasha_latency_ms_p50 p50 latency (ms)",
            f"bhasha_latency_ms_p50 {s['p50_latency_ms']}",
            "# HELP bhasha_latency_ms_p95 p95 latency (ms)",
            f"bhasha_latency_ms_p95 {s['p95_latency_ms']}",
            "# HELP bhasha_latency_ms_p99 p99 latency (ms)",
            f"bhasha_latency_ms_p99 {s['p99_latency_ms']}",
        ]
        for lang, cnt in s["by_language"].items():
            lines.append(f'bhasha_requests_by_language{{language="{lang}"}} {cnt}')
        return "\n".join(lines) + "\n"


def _pctile(xs: list[int], q: int) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)
