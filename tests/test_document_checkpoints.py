from src.bdbu_agent.document_checkpoints import DocumentCheckpointStore, document_run_key
from src.bdbu_agent.document_ir import parse_document_ir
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
    migrated = store.load_ir("legacy", 0, 0, expected_sections=["chapter1"])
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


def test_single_section_checkpoint_migrates_from_old_multi_section_row(tmp_path):
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")
    old = parse_document_ir(
        "[[SECTION:first]]\n第一章\n[[SECTION:second]]\n第二章"
    )
    store.save_ir("old-run", 0, 0, ["first", "second"], old)

    migrated = store.load_section_from_run("old-run", 0, "second")

    assert migrated is not None
    assert [section.section_id for section in migrated.sections] == ["second"]
    assert migrated.sections[0].blocks[0].text == "第二章"
    assert migrated.warnings[-1]["code"] == "migrated_multi_section_checkpoint"
