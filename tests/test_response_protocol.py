from pathlib import Path

from src.bdbu_agent.input_normalizer import normalize_input_items
from src.bdbu_agent.response_protocol import ItemType, ResponseItem, RunEvent, RunStatus, RunStore


def test_run_store_persists_typed_items_and_events(tmp_path: Path):
    store = RunStore(tmp_path / "runs.sqlite3")
    store.create_run(
        "run-1",
        "conversation-1",
        model="gpt-oss-20b",
        items=[ResponseItem(ItemType.INPUT_TEXT, "建立報告", role="user")],
    )
    store.append_event("run-1", RunEvent("run.in_progress", RunStatus.RUNNING, "分析附件", 20, "讀取中"))
    store.append_item("run-1", ResponseItem(ItemType.ARTIFACT, None, metadata={"name": "report.docx"}))

    run = store.get_run("run-1")
    assert run is not None
    assert run.status == "running"
    assert [item["type"] for item in run.items] == ["input_text", "artifact"]
    assert run.events[-1]["stage"] == "分析附件"


def test_input_normalizer_keeps_file_identity_and_role_without_bytes():
    items = normalize_input_items(
        "依範本產生文件",
        [{"name": "需求範本.docx", "size": 1234, "source": "upload"}],
        task_type="template_document",
        constraints={"format_choice": "docx"},
    )
    assert [str(item.type) for item in items] == ["input_text", "template_file", "user_constraint"]
    assert items[1].content is None
    assert items[1].metadata["attachment_role"] == "template"
    assert items[1].metadata["name"] == "需求範本.docx"

