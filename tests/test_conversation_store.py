import json
import threading
import pytest

from src.bdbu_agent.conversation_store import (
    as_model_messages,
    append_job_result,
    append_conversation_message,
    conversation_has_job_result,
    conversation_references_job,
    load_artifact_bytes,
    load_conversation,
    load_state,
    mutate_state,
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


def test_retention_reference_check_fails_closed_on_corrupt_primary(tmp_path):
    messages = [{"role": "user", "content": "question", "job_id": "keep-job"}]
    save_conversation(tmp_path, "chat", messages)
    save_conversation(tmp_path, "chat", messages)
    (tmp_path / "chat.json").write_text("broken", encoding="utf-8")

    with pytest.raises(ValueError, match="could not be verified"):
        conversation_references_job(tmp_path, "chat", "keep-job")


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


def test_model_messages_keep_old_same_conversation_turns_without_count_slice():
    messages = []
    for index in range(20):
        messages.extend([
            {"role": "user", "content": f"偏好設定 {index}"},
            {"role": "assistant", "content": f"已記住 {index}"},
        ])

    history = as_model_messages(
        messages,
        current_prompt="我先前的偏好設定是什麼？",
        max_total_chars=20_000,
    )

    assert history[0]["content"] == "偏好設定 0"
    assert history[-1]["content"] == "已記住 19"


def test_model_messages_compact_long_document_answer_around_followup_topic():
    long_answer = (
        "文件摘要\n\n" + ("一般內容。" * 8_000)
        + "\n\n## 系統安全設計\n\n身分驗證採用多因素驗證與最小權限。"
        + ("附錄內容。" * 8_000)
    )
    history = as_model_messages(
        [
            {"role": "user", "content": "請產出規格書"},
            {"role": "assistant", "content": long_answer},
        ],
        current_prompt="請說明系統安全設計的身分驗證",
        max_total_chars=30_000,
        max_message_chars=8_000,
    )

    assert len(history[1]["content"]) <= 8_000
    assert "系統安全設計" in history[1]["content"]
    assert "身分驗證" in history[1]["content"]
    assert "原始回答仍保存在聊天紀錄" in history[1]["content"]


def test_model_messages_bound_total_history_and_retain_older_memory():
    messages = []
    for index in range(12):
        messages.extend([
            {"role": "user", "content": f"需求 {index} " + "甲" * 1_000},
            {"role": "assistant", "content": f"結果 {index} " + "乙" * 1_000},
        ])

    history = as_model_messages(
        messages,
        current_prompt="需求 0",
        max_total_chars=10_000,
        max_message_chars=4_000,
    )

    assert sum(len(str(item["content"])) for item in history) <= 10_000
    assert "較早回合" in history[0]["content"]
    assert "需求 0" in history[0]["content"]
    assert "結果 11" in history[-1]["content"]


def test_workbench_state_round_trip_preserves_outputs(tmp_path):
    state = {"task": "建立報告", "steps": [{"status": "complete", "artifacts": [{"data": b"report"}]}]}

    save_state(tmp_path, "agent_plan", state)

    assert load_state(tmp_path, "agent_plan") == state


def test_concurrent_state_mutations_merge_latest_index(tmp_path):
    save_state(tmp_path, "chat_index", [])
    barrier = threading.Barrier(2)

    def add(entry):
        barrier.wait(timeout=2)
        mutate_state(
            tmp_path,
            "chat_index",
            lambda current: [*current, entry],
            default=[],
        )

    first = threading.Thread(target=add, args=({"id": "a"},))
    second = threading.Thread(target=add, args=({"id": "b"},))
    first.start()
    second.start()
    first.join(timeout=3)
    second.join(timeout=3)
    assert {item["id"] for item in load_state(tmp_path, "chat_index")} == {"a", "b"}


def test_background_result_is_not_appended_after_user_message_was_removed(tmp_path):
    save_conversation(tmp_path, "chat", [])

    appended = append_job_result(
        tmp_path, "chat", "obsolete-job", {"role": "assistant", "content": "不應出現"}
    )

    assert appended is False
    assert load_conversation(tmp_path, "chat") == []


def test_background_result_writes_recoverable_idempotent_receipt(tmp_path):
    save_conversation(tmp_path, "chat", [{"role": "user", "content": "question", "job_id": "job-1"}])
    result = {"role": "assistant", "content": "answer"}

    assert append_job_result(tmp_path, "chat", "job-1", result) is True
    assert conversation_has_job_result(tmp_path, "chat", "job-1") is True
    assert append_job_result(tmp_path, "chat", "job-1", result) is False
    assert result == {"role": "assistant", "content": "answer"}
    assert len(load_conversation(tmp_path, "chat")) == 2


def test_background_results_remain_paired_when_jobs_finish_out_of_order(tmp_path):
    save_conversation(tmp_path, "chat", [
        {"role": "user", "content": "A", "job_id": "job-a"},
        {"role": "user", "content": "B", "job_id": "job-b"},
    ])
    append_job_result(tmp_path, "chat", "job-b", {"role": "assistant", "content": "B answer"})
    append_job_result(tmp_path, "chat", "job-a", {"role": "assistant", "content": "A answer"})

    assert [(item["role"], item["job_id"]) for item in load_conversation(tmp_path, "chat")] == [
        ("user", "job-a"),
        ("assistant", "job-a"),
        ("user", "job-b"),
        ("assistant", "job-b"),
    ]


def test_concurrent_session_appends_do_not_lose_messages(tmp_path):
    save_conversation(tmp_path, "chat", [])
    barrier = threading.Barrier(2)

    def append(job_id):
        barrier.wait(timeout=2)
        append_conversation_message(
            tmp_path,
            "chat",
            {"role": "user", "content": job_id, "job_id": job_id},
        )

    first = threading.Thread(target=append, args=("job-a",))
    second = threading.Thread(target=append, args=("job-b",))
    first.start()
    second.start()
    first.join(timeout=3)
    second.join(timeout=3)
    assert {item["job_id"] for item in load_conversation(tmp_path, "chat")} == {
        "job-a", "job-b"
    }


def test_delete_conversation_removes_only_selected_chat(tmp_path):
    save_conversation(tmp_path, "chat_a", [{"role": "user", "content": "A", "job_id": "a-job"}])
    save_conversation(tmp_path, "chat_b", [{"role": "user", "content": "B"}])
    append_job_result(tmp_path, "chat_a", "a-job", {"role": "assistant", "content": "done"})

    assert delete_conversation(tmp_path, "chat_a") is True
    assert load_conversation(tmp_path, "chat_a") == []
    assert conversation_has_job_result(tmp_path, "chat_a", "a-job") is False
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


def test_failed_metadata_commit_does_not_delete_previous_artifact(tmp_path, monkeypatch):
    from src.bdbu_agent import conversation_store

    original = [{
        "role": "assistant",
        "content": "done",
        "artifact": {"name": "report.docx", "data": b"original"},
    }]
    save_conversation(tmp_path, "chat", original)
    artifact = load_conversation(tmp_path, "chat")[0]["artifact"]
    artifact_path = tmp_path.parent / artifact["artifact_path"]
    assert artifact_path.is_file()

    monkeypatch.setattr(
        conversation_store,
        "_write_json_atomic_unlocked",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("replace failed")),
    )
    with pytest.raises(OSError, match="replace failed"):
        save_conversation(tmp_path, "chat", [{"role": "assistant", "content": "new"}])
    assert artifact_path.is_file()
