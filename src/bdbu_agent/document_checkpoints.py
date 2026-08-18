"""Durable chapter checkpoints for resumable long-document generation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


def document_run_key(
    prompt: str,
    model: str,
    templates: list[dict],
    document_strategy: str = "完整內容優先",
) -> str:
    identity = {
        "prompt": prompt,
        "model": model,
        "document_strategy": document_strategy,
        "templates": [
            {"sha256": hashlib.sha256(item["data"]).hexdigest()}
            for item in templates
        ],
    }
    return hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


class DocumentCheckpointStore:
    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_chapters(
                    run_key TEXT NOT NULL, template_no INTEGER NOT NULL,
                    chapter_no INTEGER NOT NULL, section_ids_json TEXT NOT NULL,
                    content TEXT NOT NULL, status TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(run_key, template_no, chapter_no)
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=20)

    def load(self, run_key: str, template_no: int, chapter_no: int) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT content FROM document_chapters
                   WHERE run_key=? AND template_no=? AND chapter_no=? AND status='complete'""",
                (run_key, template_no, chapter_no),
            ).fetchone()
        return row[0] if row else None

    def save(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        section_ids: list[str],
        content: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapters(
                    run_key,template_no,chapter_no,section_ids_json,content,status
                ) VALUES(?,?,?,?,?,'complete')
                ON CONFLICT(run_key,template_no,chapter_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,
                    content=excluded.content,status='complete',updated_at=CURRENT_TIMESTAMP""",
                (run_key, template_no, chapter_no, json.dumps(section_ids, ensure_ascii=False), content),
            )

    def progress(self, run_key: str) -> dict:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT template_no,chapter_no,status,updated_at FROM document_chapters
                   WHERE run_key=? ORDER BY template_no,chapter_no""",
                (run_key,),
            ).fetchall()
        return {
            "completed": len(rows),
            "chapters": [
                {"template_no": row[0], "chapter_no": row[1], "status": row[2], "updated_at": row[3]}
                for row in rows
            ],
        }
