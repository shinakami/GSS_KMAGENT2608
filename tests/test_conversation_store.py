import json

from src.bdbu_agent.conversation_store import (
    as_model_messages,
    append_job_result,
    load_artifact_bytes,
    load_conversation,
    load_state,
    normalize_general_chat_index,
    save_conversation,
    save_state,
    delete_conversation,
)


def test_conversation_round_trip_preserves_artifact_bytes(tmp_path):
    messages = [
        {"role": "user", "content": "請建立檔案", "prompt": "請建立檔案"},
        {
            "role": "assistant",
            "content": "完成",
            "artifact": {"name": "result.docx", "mime": "application/octet-stream", "data": b"PK\x03\x04"},
            "sources": [{"title": "Source", "url": "https://example.com", "snippet": "Example"}],
        },
    ]

    save_conversation(tmp_path, "general_chat", messages)

    loaded = load_conversation(tmp_path, "general_chat")
    assert "data" not in loaded[1]["artifact"]
    assert load_artifact_bytes(tmp_path, loaded[1]["artifact"]) == b"PK\x03\x04"
    assert loaded[1]["artifact"]["size"] == 4
    serialized = json.loads((tmp_path / "general_chat.json").read_text(encoding="utf-8"))
    assert "data" not in serialized[1]["artifact"]
    assert serialized[1]["artifact"]["artifact_path"].startswith("artifacts/")


def test_invalid_conversation_returns_empty_list(tmp_path):
    (tmp_path / "general_chat.json").write_text("not-json", encoding="utf-8")

    assert load_conversation(tmp_path, "general_chat") == []


def test_conversation_recovers_from_last_valid_backup(tmp_path):
    save_conversation(tmp_path, "chat", [{"role": "user", "content": "first"}])
    save_conversation(tmp_path, "chat", [{"role": "user", "content": "second"}])
    (tmp_path / "chat.json").write_text("broken", encoding="utf-8")

    assert load_conversation(tmp_path, "chat")[0]["content"] == "first"


def test_non_binary_data_field_is_not_removed(tmp_path):
    messages = [{"role": "assistant", "content": "ok", "metadata": {"data": "keep-me"}}]
    save_conversation(tmp_path, "chat", messages)
    assert load_conversation(tmp_path, "chat")[0]["metadata"]["data"] == "keep-me"


def test_model_messages_exclude_ui_only_metadata():
    messages = [
        {"role": "user", "content": "問題", "prompt": "問題", "id": 0},
        {"role": "assistant", "content": "回答", "artifact": {"data": b"file"}, "sources": []},
    ]

    assert as_model_messages(messages) == [
        {"role": "user", "content": "問題"},
        {"role": "assistant", "content": "回答"},
    ]


def test_workbench_state_round_trip_preserves_outputs(tmp_path):
    state = {"task": "建立報告", "steps": [{"status": "complete", "artifacts": [{"data": b"report"}]}]}

    save_state(tmp_path, "agent_plan", state)

    assert load_state(tmp_path, "agent_plan") == state


def test_background_result_is_not_appended_after_user_message_was_removed(tmp_path):
    save_conversation(tmp_path, "chat", [])

    appended = append_job_result(
        tmp_path, "chat", "obsolete-job", {"role": "assistant", "content": "不應出現"}
    )

    assert appended is False
    assert load_conversation(tmp_path, "chat") == []


def test_delete_conversation_removes_only_selected_chat(tmp_path):
    save_conversation(tmp_path, "chat_a", [{"role": "user", "content": "A"}])
    save_conversation(tmp_path, "chat_b", [{"role": "user", "content": "B"}])

    assert delete_conversation(tmp_path, "chat_a") is True
    assert load_conversation(tmp_path, "chat_a") == []
    assert load_conversation(tmp_path, "chat_b")[0]["content"] == "B"


def test_general_chat_index_ignores_invalid_and_duplicate_entries():
    chat_id = "a" * 32
    result = normalize_general_chat_index([
        None,
        {},
        {"id": "../outside", "title": "unsafe"},
        {"id": chat_id, "title": "  "},
        {"id": chat_id, "title": "duplicate"},
    ])

    assert result == [{"id": chat_id, "title": "新對話"}]
