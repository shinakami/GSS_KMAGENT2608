"""Durable, provider-neutral run/item/event contracts for BDBU Agent.

The UI and local-model adapters use these records as the control plane.  Model
text is content only; job state, tool calls, artifacts and errors remain typed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    VALIDATING = "validating"
    COMPLETED = "completed"
    FAILED = "failed"
    RESUMABLE = "resumable"


class ItemType(StrEnum):
    INPUT_TEXT = "input_text"
    INPUT_IMAGE = "input_image"
    INPUT_FILE = "input_file"
    TEMPLATE_FILE = "template_file"
    USER_CONSTRAINT = "user_constraint"
    ASSISTANT_MESSAGE = "assistant_message"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    CITATION = "citation"
    ARTIFACT = "artifact"
    VALIDATION_RESULT = "validation_result"
    APPROVAL_REQUEST = "approval_request"
    ERROR = "error"


@dataclass(slots=True)
class ResponseItem:
    type: str
    content: Any = None
    role: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"item_{uuid.uuid4().hex}")
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ResponseItem":
        return cls(
            id=str(value.get("id") or f"item_{uuid.uuid4().hex}"),
            type=str(value["type"]),
            content=value.get("content"),
            role=value.get("role"),
            metadata=dict(value.get("metadata") or {}),
            created_at=str(value.get("created_at") or _now()),
        )


@dataclass(slots=True)
class RunEvent:
    type: str
    status: str
    stage: str = ""
    progress: int = 0
    detail: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex}")
    created_at: str = field(default_factory=_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentRun:
    id: str
    conversation_id: str
    status: str = RunStatus.QUEUED
    model: str = ""
    provider: str = "gss"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    items: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)


class RunStore:
    """SQLite event ledger used across UI reruns and process restarts."""

    def __init__(self, path: Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS agent_runs(
                    run_id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                    status TEXT NOT NULL, model TEXT NOT NULL, provider TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS run_items(
                    item_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, item_type TEXT NOT NULL,
                    role TEXT, content_json TEXT, metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES agent_runs(run_id)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS run_events(
                    event_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_type TEXT NOT NULL,
                    status TEXT NOT NULL, stage TEXT NOT NULL, progress INTEGER NOT NULL,
                    detail TEXT NOT NULL, metadata_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES agent_runs(run_id)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS run_items_by_run ON run_items(run_id,created_at)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS run_events_by_run ON run_events(run_id,created_at)"
            )

    def create_run(
        self,
        run_id: str,
        conversation_id: str,
        *,
        model: str = "",
        provider: str = "gss",
        metadata: dict[str, Any] | None = None,
        items: Iterable[ResponseItem | dict[str, Any]] = (),
    ) -> AgentRun:
        created = _now()
        with self._lock, self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO agent_runs
                   (run_id,conversation_id,status,model,provider,metadata_json,created_at,updated_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (
                    run_id, conversation_id, RunStatus.QUEUED, model, provider,
                    json.dumps(metadata or {}, ensure_ascii=False), created, created,
                ),
            )
        for item in items:
            self.append_item(run_id, item)
        self.append_event(run_id, RunEvent("run.queued", RunStatus.QUEUED, "準備工作", 0, "任務已建立"))
        return self.get_run(run_id)  # type: ignore[return-value]

    def set_status(self, run_id: str, status: str) -> None:
        with self._lock, self._connect() as connection:
            connection.execute(
                "UPDATE agent_runs SET status=?,updated_at=? WHERE run_id=?",
                (str(status), _now(), run_id),
            )

    def append_item(self, run_id: str, item: ResponseItem | dict[str, Any]) -> ResponseItem:
        normalized = item if isinstance(item, ResponseItem) else ResponseItem.from_dict(item)
        with self._lock, self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO run_items
                   (item_id,run_id,item_type,role,content_json,metadata_json,created_at)
                   VALUES(?,?,?,?,?,?,?)""",
                (
                    normalized.id, run_id, str(normalized.type), normalized.role,
                    json.dumps(normalized.content, ensure_ascii=False),
                    json.dumps(normalized.metadata, ensure_ascii=False), normalized.created_at,
                ),
            )
            connection.execute("UPDATE agent_runs SET updated_at=? WHERE run_id=?", (_now(), run_id))
        return normalized

    def append_event(self, run_id: str, event: RunEvent) -> RunEvent:
        with self._lock, self._connect() as connection:
            connection.execute(
                """INSERT OR REPLACE INTO run_events
                   (event_id,run_id,event_type,status,stage,progress,detail,metadata_json,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    event.id, run_id, event.type, str(event.status), event.stage,
                    max(0, min(100, int(event.progress))), event.detail,
                    json.dumps(event.metadata, ensure_ascii=False), event.created_at,
                ),
            )
            connection.execute(
                "UPDATE agent_runs SET status=?,updated_at=? WHERE run_id=?",
                (str(event.status), _now(), run_id),
            )
        return event

    def get_run(self, run_id: str) -> AgentRun | None:
        with self._lock, self._connect() as connection:
            run = connection.execute("SELECT * FROM agent_runs WHERE run_id=?", (run_id,)).fetchone()
            if run is None:
                return None
            items = connection.execute(
                "SELECT * FROM run_items WHERE run_id=? ORDER BY created_at,item_id", (run_id,)
            ).fetchall()
            events = connection.execute(
                "SELECT * FROM run_events WHERE run_id=? ORDER BY created_at,event_id", (run_id,)
            ).fetchall()
        return AgentRun(
            id=run["run_id"], conversation_id=run["conversation_id"], status=run["status"],
            model=run["model"], provider=run["provider"],
            metadata=json.loads(run["metadata_json"] or "{}"),
            created_at=run["created_at"], updated_at=run["updated_at"],
            items=[{
                "id": row["item_id"], "type": row["item_type"], "role": row["role"],
                "content": json.loads(row["content_json"] or "null"),
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "created_at": row["created_at"],
            } for row in items],
            events=[{
                "id": row["event_id"], "type": row["event_type"], "status": row["status"],
                "stage": row["stage"], "progress": row["progress"], "detail": row["detail"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
                "created_at": row["created_at"],
            } for row in events],
        )

