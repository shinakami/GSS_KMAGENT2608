"""Durable chapter checkpoints for resumable long-document generation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .document_ir import DocumentIR, parse_document_ir

CHECKPOINT_PROTOCOL_VERSION = "document-ir-v2-single-section"


def _compact_identity(value):
    if isinstance(value, str) and len(value) > 4096:
        return {"sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(), "chars": len(value)}
    if isinstance(value, dict):
        return {str(key): _compact_identity(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_compact_identity(item) for item in value]
    if isinstance(value, bytes):
        return {"sha256": hashlib.sha256(value).hexdigest(), "bytes": len(value)}
    return value


def document_run_key(
    prompt: str,
    model: str,
    templates: list[dict],
    document_strategy: str = "完整內容優先",
    generation_context=None,
    protocol_version: str = CHECKPOINT_PROTOCOL_VERSION,
) -> str:
    identity = {
        "prompt": prompt,
        "model": model,
        "document_strategy": document_strategy,
        "protocol_version": protocol_version,
        "generation_context": _compact_identity(generation_context or {}),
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
            columns = {row[1] for row in connection.execute("PRAGMA table_info(document_chapters)")}
            if "ir_json" not in columns:
                connection.execute("ALTER TABLE document_chapters ADD COLUMN ir_json TEXT NOT NULL DEFAULT ''")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_chapter_attempts(
                    run_key TEXT NOT NULL, template_no INTEGER NOT NULL,
                    chapter_no INTEGER NOT NULL, attempt_no INTEGER NOT NULL,
                    section_ids_json TEXT NOT NULL, raw_output TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL, error TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(run_key,template_no,chapter_no,attempt_no)
                )"""
            )
        self.cleanup(max_age_days=90, keep_recent_runs=100)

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

    def load_ir(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        *,
        expected_sections=(),
        allowed_tables=(),
        template_identity: str = "",
    ) -> DocumentIR | None:
        """Load typed checkpoints, converting legacy text checkpoints on demand."""
        with self._connect() as connection:
            row = connection.execute(
                """SELECT content,ir_json FROM document_chapters
                   WHERE run_key=? AND template_no=? AND chapter_no=? AND status='complete'""",
                (run_key, template_no, chapter_no),
            ).fetchone()
        if not row:
            return None
        if row[1]:
            return DocumentIR.from_json(row[1])
        return parse_document_ir(
            row[0],
            expected_sections=expected_sections,
            allowed_tables=allowed_tables,
            template_identity=template_identity,
        )

    def load_section_from_run(
        self,
        run_key: str,
        template_no: int,
        section_id: str,
        *,
        template_identity: str = "",
    ) -> DocumentIR | None:
        """Migrate one section out of an older multi-section checkpoint row."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT content,ir_json FROM document_chapters
                   WHERE run_key=? AND template_no=? AND status='complete'
                   ORDER BY chapter_no""",
                (run_key, template_no),
            ).fetchall()
        for content, ir_json in rows:
            try:
                document = DocumentIR.from_json(ir_json) if ir_json else parse_document_ir(content)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            matches = [section for section in document.sections if section.section_id == section_id]
            if not matches:
                continue
            return DocumentIR(
                sections=matches,
                template_id=template_identity or document.template_id,
                schema_version=document.schema_version,
                warnings=[
                    *document.warnings,
                    {
                        "code": "migrated_multi_section_checkpoint",
                        "severity": "info",
                        "section_id": section_id,
                    },
                ],
                metadata={**document.metadata, "migrated_from_run": run_key},
            )
        return None

    def save_ir(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        section_ids: list[str],
        document: DocumentIR,
        *,
        legacy_content: str = "",
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapters(
                    run_key,template_no,chapter_no,section_ids_json,content,status,ir_json
                ) VALUES(?,?,?,?,?,'complete',?)
                ON CONFLICT(run_key,template_no,chapter_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,content=excluded.content,
                    status='complete',ir_json=excluded.ir_json,updated_at=CURRENT_TIMESTAMP""",
                (
                    run_key, template_no, chapter_no,
                    json.dumps(section_ids, ensure_ascii=False), legacy_content, document.to_json(),
                ),
            )

    def record_attempt(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        attempt_no: int,
        section_ids: list[str],
        *,
        raw_output: str = "",
        status: str,
        error: str = "",
    ) -> None:
        """Persist raw model evidence even when a section cannot be parsed."""
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapter_attempts(
                    run_key,template_no,chapter_no,attempt_no,section_ids_json,
                    raw_output,status,error
                ) VALUES(?,?,?,?,?,?,?,?)
                ON CONFLICT(run_key,template_no,chapter_no,attempt_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,
                    raw_output=excluded.raw_output,status=excluded.status,
                    error=excluded.error,updated_at=CURRENT_TIMESTAMP""",
                (
                    run_key, template_no, chapter_no, attempt_no,
                    json.dumps(section_ids, ensure_ascii=False), raw_output[-200000:],
                    status, error[:2000],
                ),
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

    def cleanup(self, *, max_age_days: int = 90, keep_recent_runs: int = 100) -> int:
        """Remove only old, regenerable checkpoints while retaining recent runs."""
        max_age_days = max(1, int(max_age_days))
        keep_recent_runs = max(1, int(keep_recent_runs))
        with self._connect() as connection:
            before = connection.total_changes
            connection.execute(
                """DELETE FROM document_chapters
                   WHERE updated_at < datetime('now', ?)
                     AND run_key NOT IN (
                         SELECT run_key FROM document_chapters
                         GROUP BY run_key ORDER BY MAX(updated_at) DESC LIMIT ?
                     )""",
                (f"-{max_age_days} days", keep_recent_runs),
            )
            return connection.total_changes - before
