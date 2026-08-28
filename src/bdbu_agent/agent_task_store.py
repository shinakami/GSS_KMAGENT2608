"""Persistent user-defined agents and their independent task conversations."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .sqlite_utils import sqlite_connection


DEFAULT_AGENT_TOOLS = [
    "knowledge_search",
    "web_search",
    "list_files",
    "read_file",
    "write_text_file",
    "create_file",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AgentTaskStore:
    """SQLite registry for reusable Agent definitions and durable task chats."""

    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS agent_profiles(
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    instructions TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    tools_json TEXT NOT NULL,
                    max_rounds INTEGER NOT NULL DEFAULT 6,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_tasks(
                    task_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL REFERENCES agent_profiles(agent_id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'idle',
                    last_job_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_agent_tasks_agent_updated
                    ON agent_tasks(agent_id, updated_at DESC);
                """
            )

    def _connect(self):
        return sqlite_connection(
            self.database,
            timeout=20,
            row_factory=sqlite3.Row,
            pragmas=("PRAGMA foreign_keys=ON",),
        )

    @staticmethod
    def _profile(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        value = dict(row)
        try:
            value["tools"] = json.loads(value.pop("tools_json"))
        except (TypeError, ValueError):
            value["tools"] = list(DEFAULT_AGENT_TOOLS)
        return value

    @staticmethod
    def _task(row: sqlite3.Row | None) -> dict[str, Any] | None:
        return dict(row) if row is not None else None

    def ensure_default(self, model: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
        profiles = self.list_profiles()
        if profiles:
            profile = profiles[0]
        else:
            profile = self.create_profile(
                "BDBU 任務 Agent",
                "依照使用者目標持續執行任務；先確認限制與完成條件，再使用已授權工具完成並驗證成果。",
                model=model,
                tools=DEFAULT_AGENT_TOOLS,
            )
        tasks = self.list_tasks(profile["agent_id"])
        task = tasks[0] if tasks else self.create_task(profile["agent_id"], "新任務")
        return profile, task

    def list_profiles(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM agent_profiles ORDER BY updated_at DESC, created_at DESC, rowid DESC"
            ).fetchall()
        return [self._profile(row) for row in rows]

    def get_profile(self, agent_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM agent_profiles WHERE agent_id=?", (agent_id,)
            ).fetchone()
        return self._profile(row)

    def create_profile(
        self,
        name: str,
        instructions: str,
        *,
        model: str = "",
        tools: list[str] | None = None,
        max_rounds: int = 6,
    ) -> dict[str, Any]:
        agent_id = uuid.uuid4().hex
        timestamp = _now()
        clean_tools = sorted(set(tools or DEFAULT_AGENT_TOOLS))
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO agent_profiles(
                    agent_id,name,instructions,model,tools_json,max_rounds,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (
                    agent_id, name.strip()[:80] or "未命名 Agent", instructions.strip(), model,
                    json.dumps(clean_tools, ensure_ascii=False), max(1, min(12, int(max_rounds))),
                    timestamp, timestamp,
                ),
            )
        return self.get_profile(agent_id)

    def update_profile(self, agent_id: str, **changes: Any) -> dict[str, Any]:
        current = self.get_profile(agent_id)
        if current is None:
            raise KeyError(agent_id)
        name = str(changes.get("name", current["name"])).strip()[:80] or current["name"]
        instructions = str(changes.get("instructions", current["instructions"])).strip()
        model = str(changes.get("model", current["model"]))
        tools = sorted(set(changes.get("tools", current["tools"])))
        max_rounds = max(1, min(12, int(changes.get("max_rounds", current["max_rounds"]))))
        with self._connect() as connection:
            connection.execute(
                """UPDATE agent_profiles SET name=?,instructions=?,model=?,tools_json=?,
                   max_rounds=?,updated_at=? WHERE agent_id=?""",
                (name, instructions, model, json.dumps(tools, ensure_ascii=False), max_rounds, _now(), agent_id),
            )
        return self.get_profile(agent_id)

    def delete_profile(self, agent_id: str) -> list[str]:
        task_ids = [item["task_id"] for item in self.list_tasks(agent_id)]
        with self._connect() as connection:
            connection.execute("DELETE FROM agent_profiles WHERE agent_id=?", (agent_id,))
        return task_ids

    def list_tasks(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM agent_tasks"
        params: tuple[Any, ...] = ()
        if agent_id:
            query += " WHERE agent_id=?"
            params = (agent_id,)
        query += " ORDER BY updated_at DESC, created_at DESC, rowid DESC"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [self._task(row) for row in rows]

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM agent_tasks WHERE task_id=?", (task_id,)).fetchone()
        return self._task(row)

    def create_task(self, agent_id: str, title: str = "新任務") -> dict[str, Any]:
        if self.get_profile(agent_id) is None:
            raise KeyError(agent_id)
        task_id = uuid.uuid4().hex
        timestamp = _now()
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO agent_tasks(
                    task_id,agent_id,title,status,created_at,updated_at
                ) VALUES(?,?,?,'idle',?,?)""",
                (task_id, agent_id, title.strip()[:80] or "新任務", timestamp, timestamp),
            )
        return self.get_task(task_id)

    def update_task(self, task_id: str, **changes: Any) -> dict[str, Any]:
        current = self.get_task(task_id)
        if current is None:
            raise KeyError(task_id)
        title = str(changes.get("title", current["title"])).strip()[:80] or current["title"]
        status = str(changes.get("status", current["status"]))
        last_job_id = changes.get("last_job_id", current.get("last_job_id"))
        with self._connect() as connection:
            connection.execute(
                """UPDATE agent_tasks SET title=?,status=?,last_job_id=?,updated_at=?
                   WHERE task_id=?""",
                (title, status, last_job_id, _now(), task_id),
            )
        return self.get_task(task_id)

    def delete_task(self, task_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM agent_tasks WHERE task_id=?", (task_id,))
        return bool(cursor.rowcount)
