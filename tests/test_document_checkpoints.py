from src.bdbu_agent.document_checkpoints import DocumentCheckpointStore, document_run_key
from src.bdbu_agent.document_ir import DocumentBlock, DocumentIR, DocumentSection, parse_document_ir
import sqlite3


def test_document_checkpoints_round_trip_and_stable_key(tmp_path):
    templates = [{"name": "template.docx", "data": b"template"}]
    first = document_run_key("request", "model", templates)
    second = document_run_key("request", "model", templates)
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")

    store.save(first, 0, 0, ["chapter1"], "chapter content")

    assert first == second
    assert store.load(first, 0, 0) == "chapter content"
    assert store.progress(first)["completed"] == 1


def test_checkpoint_key_changes_with_knowledge_and_generation_context():
    templates = [{"name": "template.docx", "data": b"template"}]
    old = document_run_key(
        "request", "model", templates,
        generation_context={"knowledge": "old", "reasoning": "low"},
    )
    updated_knowledge = document_run_key(
        "request", "model", templates,
        generation_context={"knowledge": "new", "reasoning": "low"},
    )
    updated_settings = document_run_key(
        "request", "model", templates,
        generation_context={"knowledge": "old", "reasoning": "high"},
    )

    assert len({old, updated_knowledge, updated_settings}) == 3
    assert old != document_run_key(
        "request", "model", templates,
        generation_context={"knowledge": "old", "reasoning": "low"},
        protocol_version="chapter-generation-v3",
    )
    assert old != document_run_key(
        "request", "model", templates,
        generation_context={"knowledge": "old", "reasoning": "low"},
        protocol_version="document-ir-v1",
    )


def test_document_ir_checkpoint_round_trip_and_legacy_migration(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    document = parse_document_ir("[[SECTION:chapter1]]\n完整內容")
    store.save_ir("typed", 0, 0, ["chapter1"], document, legacy_content="legacy backup")

    loaded = store.load_ir("typed", 0, 0)
    assert loaded is not None
    assert loaded.sections[0].blocks[0].text == "完整內容"

    store.save("legacy", 0, 0, ["chapter1"], "[[SECTION:chapter1]]\n舊格式內容")
    migrated = store.load_ir(
        "legacy", 0, 0,
        expected_sections=["chapter1"],
        allow_legacy_migration=True,
    )
    assert migrated is not None
    assert migrated.sections[0].blocks[0].text == "舊格式內容"


def test_checkpoint_persists_raw_failed_and_successful_attempts(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    store.record_attempt(
        "run", 0, 2, 1, ["security"], raw_output="plain model output",
        status="failed", error="missing marker",
    )
    with sqlite3.connect(tmp_path / "checkpoints.sqlite3") as connection:
        row = connection.execute(
            "SELECT raw_output,status,error FROM document_chapter_attempts"
        ).fetchone()
    assert row == ("plain model output", "failed", "missing marker")


def test_checkpoint_exposes_prior_raw_attempts_for_strict_local_recovery(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    store.record_attempt(
        "run", 0, 2, 1, ["security"], raw_output='{"sections":[]}',
        status="failed", error="old parser rejected it", actual_model="structure-model",
        context_audit={"kept_evidence_ids": ["K123456789ABC"]},
    )

    attempts = store.load_attempts("run", 0, 2)

    assert attempts == [{
        "attempt_no": 1,
        "raw_output": '{"sections":[]}',
        "status": "failed",
        "error": "old parser rejected it",
        "actual_model": "structure-model",
        "context_audit": {"kept_evidence_ids": ["K123456789ABC"]},
    }]


def test_single_section_checkpoint_migrates_from_old_multi_section_row(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    old = parse_document_ir(
        "[[SECTION:first]]\n第一章\n[[SECTION:second]]\n第二章"
    )
    store.save_ir("old-run", 0, 0, ["first", "second"], old)

    migrated = store.load_section_from_run(
        "old-run", 0, "second", allow_legacy_migration=True
    )

    assert migrated is not None
    assert [section.section_id for section in migrated.sections] == ["second"]
    assert migrated.sections[0].blocks[0].text == "第二章"
    assert migrated.warnings[-1]["code"] == "migrated_multi_section_checkpoint"


def test_legacy_checkpoint_is_isolated_until_explicit_migration(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    store.save("legacy", 0, 0, ["chapter1"], "[[SECTION:chapter1]]\n舊內容")

    assert store.load_ir("legacy", 0, 0, expected_sections=["chapter1"]) is None
    with sqlite3.connect(tmp_path / "checkpoints.sqlite3") as connection:
        status = connection.execute(
            "SELECT status FROM document_chapters WHERE run_key='legacy'"
        ).fetchone()[0]
    assert status == "needs_repair"


def test_invalid_checkpoint_is_saved_as_needs_repair_and_never_loaded(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    contract = [{
        "section_id": "requirements",
        "tables": [{
            "table_id": "req_table",
            "section_id": "requirements",
            "required": True,
            "fields": [{"field_id": "id"}, {"field_id": "description"}],
        }],
    }]
    invalid = DocumentIR(sections=[DocumentSection(
        "requirements",
        blocks=[DocumentBlock("paragraph", text="只有正文，缺少必填表格")],
    )])
    audit = store.save_ir(
        "strict", 0, 0, ["requirements"], invalid,
        expected_sections=contract,
        allowed_tables=contract[0]["tables"],
    )

    assert audit["status"] == "failed"
    assert store.load_ir(
        "strict", 0, 0,
        expected_sections=contract,
        allowed_tables=contract[0]["tables"],
    ) is None
    assert store.progress("strict") == {
        "completed": 0,
        "needs_repair": 1,
        "chapters": store.progress("strict")["chapters"],
    }


def test_run_key_uses_content_and_system_contract_identity():
    templates = [{"name": "template.docx", "data": b"template"}]
    base = document_run_key(
        "request", "model", templates,
        job_spec={"system_sha256": "a", "knowledge": [{"content_sha256": "one"}]},
    )
    assert base != document_run_key(
        "request", "model", templates,
        job_spec={"system_sha256": "b", "knowledge": [{"content_sha256": "one"}]},
    )
    assert base != document_run_key(
        "request", "model", templates,
        job_spec={"system_sha256": "a", "knowledge": [{"content_sha256": "two"}]},
    )


def test_unfinished_received_attempt_is_marked_orphaned_on_restart(tmp_path):
    database = tmp_path / "checkpoints.sqlite3"
    store = DocumentCheckpointStore(database)
    store.record_attempt(
        "run", 0, 0, 1, ["section"], raw_output="raw",
        status="received",
    )
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE document_chapter_attempts SET updated_at=datetime('now','-10 minutes')"
        )

    DocumentCheckpointStore(database)

    with sqlite3.connect(database) as connection:
        status, error = connection.execute(
            "SELECT status,error FROM document_chapter_attempts"
        ).fetchone()
    assert status == "orphaned"
    assert "before DocumentIR validation" in error


def test_checkpoint_contract_fingerprint_rejects_changed_template_contract(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    old_contract = [{"section_id": "overview", "title": "概述"}]
    document = parse_document_ir(
        "[[SECTION:overview]]\n舊契約內容", expected_sections=old_contract,
        template_identity="TPL-ONE",
    )
    store.save_ir(
        "run", 0, 0, ["overview"], document,
        expected_sections=old_contract, template_identity="TPL-ONE",
        generation_policy="complete|v1",
    )

    assert store.load_ir(
        "run", 0, 0,
        expected_sections=old_contract, template_identity="TPL-ONE",
        generation_policy="complete|v1",
    ) is not None
    assert store.load_ir(
        "run", 0, 0,
        expected_sections=[{"section_id": "overview", "title": "新概述"}],
        template_identity="TPL-TWO", generation_policy="complete|v2",
    ) is None

    with sqlite3.connect(tmp_path / "checkpoints.sqlite3") as connection:
        status, validation = connection.execute(
            "SELECT status,validation_json FROM document_chapters WHERE run_key='run'"
        ).fetchone()
    assert status == "needs_repair"
    assert "checkpoint_contract_fingerprint_mismatch" in validation
