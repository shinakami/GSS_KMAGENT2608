"""Persistent model capability observations from benchmarks and live calls."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .sqlite_utils import sqlite_connection


def _endpoint_key(base_url: object) -> str:
    raw = str(base_url or "default").rstrip("/")
    try:
        parsed = urlsplit(raw)
        if parsed.hostname:
            host = parsed.hostname
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = host + (f":{parsed.port}" if parsed.port is not None else "")
            raw = urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        pass
    return raw.casefold()


def _database() -> Path:
    configured = os.getenv("BDBU_MODEL_CAPABILITY_DB", "").strip()
    return Path(configured or Path(__file__).resolve().parents[2] / ".bdbu_data" / "model_capabilities.sqlite3")


def record_capability(base_url: object, model: str, capability: str, value, *, source: str) -> None:
    database = _database()
    database.parent.mkdir(parents=True, exist_ok=True)
    try:
        with sqlite_connection(database, timeout=10) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS model_capabilities(
                       endpoint TEXT NOT NULL, model TEXT NOT NULL, capability TEXT NOT NULL,
                       value_json TEXT NOT NULL, source TEXT NOT NULL, observed_at REAL NOT NULL,
                       PRIMARY KEY(endpoint,model,capability))"""
            )
            connection.execute(
                "INSERT OR REPLACE INTO model_capabilities VALUES(?,?,?,?,?,?)",
                (
                    _endpoint_key(base_url), str(model), str(capability),
                    json.dumps(value, ensure_ascii=False), str(source), time.time(),
                ),
            )
    except Exception:
        return


def observed_capabilities(base_url: object, model: str) -> dict:
    database = _database()
    result: dict = {}
    if database.exists():
        try:
            with sqlite_connection(database, timeout=5) as connection:
                rows = connection.execute(
                    "SELECT capability,value_json,source,observed_at FROM model_capabilities "
                    "WHERE endpoint=? AND model=?",
                    (_endpoint_key(base_url), str(model)),
                ).fetchall()
            for capability, value_json, source, observed_at in rows:
                result[str(capability)] = {
                    "value": json.loads(value_json), "source": source,
                    "observed_at": float(observed_at),
                }
        except Exception:
            pass
    return result


def benchmark_capabilities(model: str, base_url: object = "") -> dict:
    path = Path(os.getenv("BDBU_MODEL_BENCHMARK_FILE", "").strip() or Path(__file__).resolve().parents[2] / ".bdbu_data" / "model_benchmarks.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    measured_url = str(payload.get("base_url") or "").rstrip("/").casefold()
    requested_url = str(base_url or "").rstrip("/").casefold()
    if requested_url and measured_url and requested_url != measured_url:
        return {}
    profile = (payload.get("models") or {}).get(str(model))
    if not isinstance(profile, dict):
        return {}
    cases = profile.get("cases") if isinstance(profile.get("cases"), list) else []
    reasoning_values = [item.get("reasoning_effort_supported") for item in cases if isinstance(item, dict)]
    response_mode = str(profile.get("response_format_capability") or "").casefold()
    return {
        "structured_outputs": response_mode in {"native", "native_compatible", "mixed"},
        "structured_output_mode": response_mode or "unknown",
        "reasoning_effort": any(value is True for value in reasoning_values),
        "benchmark_latency_seconds": profile.get("median_latency_seconds"),
    }


def capability_value(base_url: object, model: str, capability: str, default=None):
    observed = observed_capabilities(base_url, model).get(capability)
    if observed is not None:
        return observed.get("value")
    return benchmark_capabilities(model, base_url).get(capability, default)


def learn_context_window(base_url: object, model: str, exc: Exception) -> int | None:
    message = str(exc)
    patterns = (
        r"available context size\s*\(?\s*([\d,]+)\s*tokens",
        r"context(?: window| size)[^\d]{0,30}([\d,]+)\s*tokens",
        r"maximum context length is\s*([\d,]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, message, re.IGNORECASE)
        if match:
            value = int(match.group(1).replace(",", ""))
            if 8_192 <= value <= 2_000_000:
                record_capability(base_url, model, "context_window", value, source="runtime_error")
                return value
    return None
