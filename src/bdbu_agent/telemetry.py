"""Durable structured workflow telemetry with credential redaction."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
from typing import Any

from .sqlite_utils import sqlite_connection


_SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|authorization|cookie|credential|password|secret|token)$",
    re.IGNORECASE,
)


def _safe_value(value: Any, *, depth: int = 0) -> Any:
    if depth >= 5:
        return "<depth-limit>"
    if isinstance(value, dict):
        return {
            str(key): "<redacted>" if _SENSITIVE_KEY.search(str(key)) else _safe_value(item, depth=depth + 1)
            for key, item in list(value.items())[:100]
        }
    if isinstance(value, (list, tuple)):
        return [_safe_value(item, depth=depth + 1) for item in list(value)[:100]]
    if isinstance(value, bytes):
        return {"bytes": len(value)}
    if isinstance(value, str):
        return value[:2000]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return str(value)[:2000]


def _database_path() -> Path:
    configured = os.getenv("BDBU_TELEMETRY_DATABASE", "").strip()
    return Path(configured) if configured else Path(".bdbu_data") / "telemetry.sqlite3"


def emit_telemetry(
    event: str,
    *,
    trace_id: str = "",
    job_id: str = "",
    stage: str = "",
    duration_seconds: float | None = None,
    payload: dict | None = None,
) -> bool:
    """Persist one bounded event; telemetry failure never fails user work."""
    database = _database_path()
    try:
        database.parent.mkdir(parents=True, exist_ok=True)
        with sqlite_connection(database, timeout=5, pragmas=("PRAGMA journal_mode=WAL",)) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS telemetry_events(
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    trace_id TEXT NOT NULL DEFAULT '',
                    job_id TEXT NOT NULL DEFAULT '',
                    event TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT '',
                    duration_seconds REAL,
                    payload_json TEXT NOT NULL DEFAULT '{}'
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS telemetry_trace_idx ON telemetry_events(trace_id,event_id)"
            )
            cursor = connection.execute(
                """INSERT INTO telemetry_events(
                    created_at,trace_id,job_id,event,stage,duration_seconds,payload_json
                ) VALUES(?,?,?,?,?,?,?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    str(trace_id)[:80],
                    str(job_id)[:80],
                    str(event)[:120],
                    str(stage)[:120],
                    duration_seconds,
                    json.dumps(_safe_value(payload or {}), ensure_ascii=False, sort_keys=True),
                ),
            )
            should_prune = bool(cursor.lastrowid and int(cursor.lastrowid) % 1000 == 0)
        if should_prune:
            prune_telemetry()
        return True
    except Exception:
        return False


def prune_telemetry(*, max_age_days: int = 90, max_rows: int = 200_000) -> int:
    database = _database_path()
    if not database.is_file():
        return 0
    cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, max_age_days))).isoformat()
    deleted = 0
    try:
        with sqlite_connection(database, timeout=10) as connection:
            cursor = connection.execute("DELETE FROM telemetry_events WHERE created_at<?", (cutoff,))
            deleted += max(0, cursor.rowcount)
            row = connection.execute("SELECT COUNT(*) FROM telemetry_events").fetchone()
            overflow = max(0, int(row[0]) - max(1000, max_rows))
            if overflow:
                cursor = connection.execute(
                    """DELETE FROM telemetry_events WHERE event_id IN(
                        SELECT event_id FROM telemetry_events ORDER BY event_id LIMIT ?
                    )""",
                    (overflow,),
                )
                deleted += max(0, cursor.rowcount)
    except Exception:
        return deleted
    return deleted
