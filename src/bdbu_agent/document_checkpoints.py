"""Durable chapter checkpoints for resumable long-document generation."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from .document_ir import (
    DocumentIR,
    IR_SCHEMA_VERSION,
    parse_document_ir,
    repair_document_ir_contract,
    validate_document_ir,
)
from .protocol_registry import DOCUMENT_CHECKPOINT
from .sqlite_utils import sqlite_connection

CHECKPOINT_PROTOCOL_VERSION = DOCUMENT_CHECKPOINT.wire_id
CHECKPOINT_SCHEMA_VERSION = DOCUMENT_CHECKPOINT.version
_ATTEMPT_STATUSES = {
    "received", "validated", "failed", "needs_repair", "discarded", "orphaned",
}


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
    job_spec=None,
) -> str:
    immutable_spec = job_spec if job_spec is not None else generation_context or {}
    identity = {
        "job_spec_version": CHECKPOINT_SCHEMA_VERSION,
        "prompt": prompt,
        "model": model,
        "document_strategy": document_strategy,
        "protocol_version": protocol_version,
        "job_spec": _compact_identity(immutable_spec),
        "templates": [
            {
                "name": str(item.get("name") or ""),
                "sha256": hashlib.sha256(item["data"]).hexdigest(),
                "template_id": str(item.get("template_id") or ""),
            }
            for item in templates
        ],
    }
    return hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def checkpoint_contract_fingerprint(
    *,
    template_identity: str = "",
    expected_sections=(),
    allowed_tables=(),
    generation_policy: str = "",
) -> str:
    """Identify the exact structure that a typed chapter was validated against."""
    identity = {
        "checkpoint_version": CHECKPOINT_SCHEMA_VERSION,
        "document_ir_version": IR_SCHEMA_VERSION,
        "template_identity": str(template_identity or ""),
        "generation_policy": str(generation_policy or ""),
        "expected_sections": _compact_identity(list(expected_sections or ())),
        "allowed_tables": _compact_identity(list(allowed_tables or ())),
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
                """CREATE TABLE IF NOT EXISTS document_schema_meta(
                    key TEXT PRIMARY KEY, value TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            connection.execute(
                """INSERT INTO document_schema_meta(key,value) VALUES('checkpoint_schema_version',?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=CURRENT_TIMESTAMP""",
                (str(CHECKPOINT_SCHEMA_VERSION),),
            )
            connection.execute(
                """INSERT INTO document_schema_meta(key,value) VALUES('checkpoint_protocol',?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=CURRENT_TIMESTAMP""",
                (CHECKPOINT_PROTOCOL_VERSION,),
            )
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
            if "checkpoint_version" not in columns:
                connection.execute(
                    "ALTER TABLE document_chapters ADD COLUMN checkpoint_version INTEGER NOT NULL DEFAULT 1"
                )
            if "validation_json" not in columns:
                connection.execute(
                    "ALTER TABLE document_chapters ADD COLUMN validation_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "contract_fingerprint" not in columns:
                connection.execute(
                    "ALTER TABLE document_chapters "
                    "ADD COLUMN contract_fingerprint TEXT NOT NULL DEFAULT ''"
                )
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
            attempt_columns = {
                row[1] for row in connection.execute(
                    "PRAGMA table_info(document_chapter_attempts)"
                )
            }
            if "actual_model" not in attempt_columns:
                connection.execute(
                    "ALTER TABLE document_chapter_attempts "
                    "ADD COLUMN actual_model TEXT NOT NULL DEFAULT ''"
                )
            if "context_audit_json" not in attempt_columns:
                connection.execute(
                    "ALTER TABLE document_chapter_attempts "
                    "ADD COLUMN context_audit_json TEXT NOT NULL DEFAULT '{}'"
                )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS document_runs(
                    run_key TEXT PRIMARY KEY,
                    protocol_version TEXT NOT NULL,
                    job_spec_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )"""
            )
            # A 'received' row only exists between network receipt and local
            # validation. Seeing it at store startup means the former process
            # died before it could reach a terminal parsing status.
            connection.execute(
                """UPDATE document_chapter_attempts
                   SET status='orphaned',
                       error=CASE WHEN error='' THEN 'process ended before DocumentIR validation' ELSE error END,
                       updated_at=CURRENT_TIMESTAMP
                   WHERE status='received'
                     AND updated_at < datetime('now','-5 minutes')"""
            )
        self.cleanup(max_age_days=90, keep_recent_runs=100)

    def _connect(self):
        return sqlite_connection(self.database, timeout=20)

    def register_run(
        self,
        run_key: str,
        job_spec: dict,
        *,
        protocol_version: str = CHECKPOINT_PROTOCOL_VERSION,
    ) -> None:
        payload = json.dumps(_compact_identity(job_spec), ensure_ascii=False, sort_keys=True)
        with self._connect() as connection:
            connection.execute(
                """INSERT OR IGNORE INTO document_runs(run_key,protocol_version,job_spec_json)
                   VALUES(?,?,?)""",
                (run_key, protocol_version, payload),
            )
            existing = connection.execute(
                "SELECT protocol_version,job_spec_json FROM document_runs WHERE run_key=?",
                (run_key,),
            ).fetchone()
            if existing != (protocol_version, payload):
                raise ValueError("document run key collision with a different immutable JobSpec")
            connection.execute(
                "UPDATE document_runs SET updated_at=CURRENT_TIMESTAMP WHERE run_key=?",
                (run_key,),
            )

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
                    run_key,template_no,chapter_no,section_ids_json,content,status,checkpoint_version
                ) VALUES(?,?,?,?,?,'complete',1)
                ON CONFLICT(run_key,template_no,chapter_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,
                    content=excluded.content,status='complete',checkpoint_version=1,
                    validation_json='{}',ir_json='',updated_at=CURRENT_TIMESTAMP""",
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
        generation_policy: str = "",
        allow_legacy_migration: bool = False,
    ) -> DocumentIR | None:
        """Load only contract-valid checkpoints; isolate legacy rows by default."""
        with self._connect() as connection:
            row = connection.execute(
                """SELECT content,ir_json,status,checkpoint_version,contract_fingerprint FROM document_chapters
                   WHERE run_key=? AND template_no=? AND chapter_no=?""",
                (run_key, template_no, chapter_no),
            ).fetchone()
        if not row:
            return None
        content, ir_json, status, checkpoint_version, stored_fingerprint = row
        expected_fingerprint = checkpoint_contract_fingerprint(
            template_identity=template_identity,
            expected_sections=expected_sections,
            allowed_tables=allowed_tables,
            generation_policy=generation_policy,
        )
        legacy_fingerprint_migration = (
            allow_legacy_migration
            and int(checkpoint_version or 1) < CHECKPOINT_SCHEMA_VERSION
        )
        if stored_fingerprint != expected_fingerprint and not legacy_fingerprint_migration:
            self._mark_existing_needs_repair(
                run_key, template_no, chapter_no,
                {
                    "status": "failed",
                    "reason": "checkpoint_contract_fingerprint_mismatch",
                    "stored": stored_fingerprint,
                    "expected": expected_fingerprint,
                },
            )
            return None
        legacy_allowed = allow_legacy_migration and int(checkpoint_version or 1) < CHECKPOINT_SCHEMA_VERSION
        if status != "complete" and not legacy_allowed:
            return None
        if int(checkpoint_version or 1) < CHECKPOINT_SCHEMA_VERSION and not allow_legacy_migration:
            self._mark_existing_needs_repair(
                run_key, template_no, chapter_no,
                {"status": "failed", "reason": "legacy_checkpoint_version", "checkpoint_version": checkpoint_version},
            )
            return None
        try:
            if ir_json:
                document = DocumentIR.from_json(ir_json)
            elif allow_legacy_migration:
                document = parse_document_ir(
                    content,
                    expected_sections=expected_sections,
                    allowed_tables=allowed_tables,
                    template_identity=template_identity,
                )
                document.metadata["checkpoint_migrated_from"] = "legacy-text-v1"
            else:
                self._mark_existing_needs_repair(
                    run_key, template_no, chapter_no,
                    {"status": "failed", "reason": "legacy_text_checkpoint"},
                )
                return None
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self._mark_existing_needs_repair(
                run_key, template_no, chapter_no,
                {"status": "failed", "reason": "checkpoint_parse_failed", "error": str(exc)},
            )
            return None
        document = repair_document_ir_contract(
            document,
            allowed_tables=allowed_tables,
        )
        audit = validate_document_ir(
            document,
            expected_sections=expected_sections,
            allowed_tables=allowed_tables,
        )
        if document.schema_version != IR_SCHEMA_VERSION or audit["status"] == "failed":
            self._mark_existing_needs_repair(run_key, template_no, chapter_no, audit)
            return None
        if template_identity and document.template_id and document.template_id != template_identity:
            self._mark_existing_needs_repair(
                run_key, template_no, chapter_no,
                {"status": "failed", "reason": "template_identity_mismatch"},
            )
            return None
        if template_identity:
            document.template_id = template_identity
        return document

    def _mark_existing_needs_repair(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        validation: dict,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """UPDATE document_chapters
                   SET status='needs_repair',validation_json=?,updated_at=CURRENT_TIMESTAMP
                   WHERE run_key=? AND template_no=? AND chapter_no=?""",
                (
                    json.dumps(validation, ensure_ascii=False, sort_keys=True),
                    run_key, template_no, chapter_no,
                ),
            )

    def load_section_from_run(
        self,
        run_key: str,
        template_no: int,
        section_id: str,
        *,
        template_identity: str = "",
        expected_sections=(),
        allowed_tables=(),
        allow_legacy_migration: bool = False,
    ) -> DocumentIR | None:
        """Explicitly migrate one section from an old run after contract validation."""
        if not allow_legacy_migration:
            return None
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT content,ir_json,checkpoint_version FROM document_chapters
                   WHERE run_key=? AND template_no=? AND status='complete'
                   ORDER BY chapter_no""",
                (run_key, template_no),
            ).fetchall()
        for content, ir_json, _checkpoint_version in rows:
            try:
                document = DocumentIR.from_json(ir_json) if ir_json else parse_document_ir(content)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
            matches = [section for section in document.sections if section.section_id == section_id]
            if not matches:
                continue
            migrated = DocumentIR(
                sections=matches,
                template_id=template_identity or document.template_id,
                schema_version=IR_SCHEMA_VERSION,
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
            audit = validate_document_ir(
                migrated,
                expected_sections=expected_sections or [{"section_id": section_id}],
                allowed_tables=allowed_tables,
            )
            if audit["status"] != "failed":
                return migrated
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
        expected_sections=(),
        allowed_tables=(),
        template_identity: str = "",
        generation_policy: str = "",
    ) -> dict:
        audit = validate_document_ir(
            document,
            expected_sections=expected_sections,
            allowed_tables=allowed_tables,
        )
        status = "complete" if audit["status"] != "failed" else "needs_repair"
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapters(
                    run_key,template_no,chapter_no,section_ids_json,content,status,ir_json,
                    checkpoint_version,validation_json,contract_fingerprint
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_key,template_no,chapter_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,content=excluded.content,
                    status=excluded.status,ir_json=excluded.ir_json,
                    checkpoint_version=excluded.checkpoint_version,
                    validation_json=excluded.validation_json,
                    contract_fingerprint=excluded.contract_fingerprint,
                    updated_at=CURRENT_TIMESTAMP""",
                (
                    run_key, template_no, chapter_no,
                    json.dumps(section_ids, ensure_ascii=False), legacy_content, status,
                    document.to_json(), CHECKPOINT_SCHEMA_VERSION,
                    json.dumps(audit, ensure_ascii=False, sort_keys=True),
                    checkpoint_contract_fingerprint(
                        template_identity=template_identity or document.template_id,
                        expected_sections=expected_sections,
                        allowed_tables=allowed_tables,
                        generation_policy=generation_policy,
                    ),
                ),
            )
        return audit

    def mark_needs_repair(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
        section_ids: list[str],
        validation: dict,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapters(
                    run_key,template_no,chapter_no,section_ids_json,content,status,ir_json,
                    checkpoint_version,validation_json
                ) VALUES(?,?,?,?,?,'needs_repair','',?,?)
                ON CONFLICT(run_key,template_no,chapter_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,content='',status='needs_repair',
                    ir_json='',checkpoint_version=excluded.checkpoint_version,
                    validation_json=excluded.validation_json,updated_at=CURRENT_TIMESTAMP""",
                (
                    run_key, template_no, chapter_no,
                    json.dumps(section_ids, ensure_ascii=False), "",
                    CHECKPOINT_SCHEMA_VERSION,
                    json.dumps(validation, ensure_ascii=False, sort_keys=True),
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
        actual_model: str = "",
        context_audit: dict | None = None,
    ) -> None:
        """Persist raw model evidence even when a section cannot be parsed."""
        if status not in _ATTEMPT_STATUSES:
            raise ValueError(f"unsupported document attempt status: {status}")
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO document_chapter_attempts(
                    run_key,template_no,chapter_no,attempt_no,section_ids_json,
                    raw_output,status,error,actual_model,context_audit_json
                ) VALUES(?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(run_key,template_no,chapter_no,attempt_no) DO UPDATE SET
                    section_ids_json=excluded.section_ids_json,
                    raw_output=excluded.raw_output,status=excluded.status,
                    error=excluded.error,actual_model=excluded.actual_model,
                    context_audit_json=excluded.context_audit_json,
                    updated_at=CURRENT_TIMESTAMP""",
                (
                    run_key, template_no, chapter_no, attempt_no,
                    json.dumps(section_ids, ensure_ascii=False), raw_output[-200000:],
                    status, error[:2000], str(actual_model or ""),
                    json.dumps(context_audit or {}, ensure_ascii=False, sort_keys=True),
                ),
            )

    def load_attempts(
        self,
        run_key: str,
        template_no: int,
        chapter_no: int,
    ) -> list[dict]:
        """Return prior raw responses for deterministic local recovery.

        Callers must still parse every payload against the current immutable
        section/table contract.  A historical model response is never trusted
        merely because it was received or was valid under an older parser.
        """
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT attempt_no,raw_output,status,error,actual_model,context_audit_json
                   FROM document_chapter_attempts
                   WHERE run_key=? AND template_no=? AND chapter_no=? AND raw_output<>''
                   ORDER BY attempt_no DESC""",
                (run_key, template_no, chapter_no),
            ).fetchall()
        attempts = []
        for attempt_no, raw_output, status, error, actual_model, context_audit_json in rows:
            try:
                context_audit = json.loads(context_audit_json or "{}")
            except json.JSONDecodeError:
                context_audit = {}
            attempts.append({
                "attempt_no": int(attempt_no),
                "raw_output": str(raw_output or ""),
                "status": str(status or ""),
                "error": str(error or ""),
                "actual_model": str(actual_model or ""),
                "context_audit": context_audit,
            })
        return attempts

    def progress(self, run_key: str) -> dict:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT template_no,chapter_no,status,updated_at FROM document_chapters
                   WHERE run_key=? ORDER BY template_no,chapter_no""",
                (run_key,),
            ).fetchall()
        return {
            "completed": sum(1 for row in rows if row[2] == "complete"),
            "needs_repair": sum(1 for row in rows if row[2] == "needs_repair"),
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
            connection.execute(
                """DELETE FROM document_chapter_attempts
                   WHERE updated_at < datetime('now', ?)
                     AND NOT EXISTS (
                         SELECT 1 FROM document_chapters chapter
                         WHERE chapter.run_key=document_chapter_attempts.run_key
                           AND chapter.template_no=document_chapter_attempts.template_no
                           AND chapter.chapter_no=document_chapter_attempts.chapter_no
                     )""",
                (f"-{max_age_days} days",),
            )
            connection.execute(
                """DELETE FROM document_runs
                   WHERE updated_at < datetime('now', ?)
                     AND NOT EXISTS (
                         SELECT 1 FROM document_chapters chapter
                         WHERE chapter.run_key=document_runs.run_key
                     )""",
                (f"-{max_age_days} days",),
            )
            return connection.total_changes - before
