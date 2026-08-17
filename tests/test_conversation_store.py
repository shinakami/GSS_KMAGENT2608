from src.bdbu_agent.conversation_store import (
    as_model_messages,
    append_job_result,
    load_conversation,
    load_state,
    save_conversation,
    save_state,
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

    assert load_conversation(tmp_path, "general_chat") == messages


def test_invalid_conversation_returns_empty_list(tmp_path):
    (tmp_path / "general_chat.json").write_text("not-json", encoding="utf-8")

    assert load_conversation(tmp_path, "general_chat") == []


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
