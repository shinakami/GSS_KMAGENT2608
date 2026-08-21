import threading
import sqlite3
from datetime import datetime

from src.bdbu_agent.chat_jobs import (
    ChatJobCancelled,
    cancel_chat_job,
    configure_job_store,
    forget_chat_job,
    get_agent_run,
    get_chat_job,
    resolve_job_approval,
    start_chat_job,
    wait_for_job_approval,
)


def test_background_job_continues_independently_of_page_run():
    release = threading.Event()
    reported = threading.Event()
    completed = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        report("部分回答")
        reported.set()
        assert release.wait(timeout=2)
        return {"role": "assistant", "content": "完整回答"}

    def on_complete(result):
        assert result["content"] == "完整回答"
        completed.set()

    start_chat_job("test-job", generate, on_complete)
    assert reported.wait(timeout=2)
    assert get_chat_job("test-job")["partial_text"] == "部分回答"

    release.set()
    assert completed.wait(timeout=2)
    snapshot = get_chat_job("test-job")
    assert snapshot["status"] == "complete"
    assert snapshot["result"]["content"] == "完整回答"
    forget_chat_job("test-job")


def test_background_job_can_be_cancelled_and_preserves_partial_answer():
    entered = threading.Event()
    release = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        register_cancel_handler(release.set)
        report("已產生內容")
        entered.set()
        release.wait(timeout=2)
        if cancelled():
            raise ChatJobCancelled()
        return {"role": "assistant", "content": "不應完成"}

    saved = []
    start_chat_job("cancel-job", generate, saved.append)
    assert entered.wait(timeout=2)
    assert cancel_chat_job("cancel-job") is True

    for _ in range(200):
        snapshot = get_chat_job("cancel-job")
        if snapshot["status"] == "cancelled":
            break
        threading.Event().wait(0.005)

    assert snapshot["status"] == "cancelled"
    assert saved[0]["content"] == "已產生內容\n\n（已停止生成）"
    assert saved[0]["workflow"]["stage"] == "已停止"
    forget_chat_job("cancel-job")


def test_background_job_exposes_structured_progress_and_persists_workflow():
    reached_stage = threading.Event()
    release = threading.Event()
    saved = []

    def generate(report, cancelled, register_cancel_handler):
        report("預覽內容", stage="模型生成內容", progress=40, detail="正在生成回答", kind="output")
        reached_stage.set()
        assert release.wait(timeout=2)
        return {"role": "assistant", "content": "完成"}

    start_chat_job("progress-job", generate, saved.append)
    assert reached_stage.wait(timeout=2)
    snapshot = get_chat_job("progress-job")
    assert snapshot["stage"] == "模型生成內容"
    assert snapshot["progress"] == 40
    assert snapshot["live_output"] == "預覽內容"
    assert snapshot["events"][0]["detail"] == "正在生成回答"

    release.set()
    for _ in range(200):
        snapshot = get_chat_job("progress-job")
        if snapshot["status"] == "complete":
            break
        threading.Event().wait(0.005)
    assert saved[0]["workflow"]["progress"] == 100
    assert saved[0]["workflow"]["events"][-1]["stage"] == "已完成"
    forget_chat_job("progress-job")


def test_non_model_workflows_do_not_block_each_other():
    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def first(report, cancelled, register_cancel_handler):
        first_started.set()
        assert release_first.wait(timeout=2)
        return {"role": "assistant", "content": "first"}

    def second(report, cancelled, register_cancel_handler):
        second_started.set()
        return {"role": "assistant", "content": "second"}

    start_chat_job("queue-first", first, lambda result: None, queue_key="same-model")
    start_chat_job("queue-second", second, lambda result: None, queue_key="same-model")
    assert first_started.wait(timeout=2)
    assert second_started.wait(timeout=2)
    release_first.set()
    forget_chat_job("queue-first")
    forget_chat_job("queue-second")


def test_job_progress_is_available_from_sqlite_after_memory_forget(tmp_path):
    configure_job_store(tmp_path / "jobs.sqlite3")
    complete = threading.Event()
    start_chat_job(
        "durable-job",
        lambda report, cancelled, register_cancel_handler: {"role": "assistant", "content": "done"},
        lambda result: complete.set(),
        queue_key="durable-model",
    )
    assert complete.wait(timeout=2)
    for _ in range(100):
        if get_chat_job("durable-job")["status"] == "complete":
            break
        threading.Event().wait(0.01)
    forget_chat_job("durable-job")
    assert get_chat_job("durable-job")["status"] == "complete"


def test_job_writes_provider_neutral_run_ledger(tmp_path):
    configure_job_store(tmp_path / "typed-jobs.sqlite3")
    complete = threading.Event()
    start_chat_job(
        "typed-run",
        lambda report, cancelled, register_cancel_handler: {"role": "assistant", "content": "done"},
        lambda result: complete.set(),
        conversation_id="general_chat_1",
        model="gpt-oss-20b",
        input_items=[{"type": "input_text", "role": "user", "content": "hello"}],
    )
    assert complete.wait(timeout=2)
    for _ in range(100):
        run = get_agent_run("typed-run")
        if run and run["status"] == "completed":
            break
        threading.Event().wait(0.01)
    assert run["conversation_id"] == "general_chat_1"
    assert [item["type"] for item in run["items"]] == ["input_text", "assistant_message"]
    assert run["events"][-1]["type"] == "run.completed"


def test_job_waits_for_explicit_action_approval():
    waiting = threading.Event()
    finished = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        waiting.set()
        approved = wait_for_job_approval(
            "approval-job", {"action": "run_python", "summary": "execute test"}
        )
        return {"role": "assistant", "content": str(approved)}

    start_chat_job("approval-job", generate, lambda result: finished.set(), queue_key="approval-model")
    assert waiting.wait(timeout=2)
    for _ in range(100):
        if get_chat_job("approval-job")["status"] == "awaiting_approval":
            break
        threading.Event().wait(0.01)
    assert get_chat_job("approval-job")["approval_request"]["action"] == "run_python"
    assert resolve_job_approval("approval-job", True) is True
    assert finished.wait(timeout=2)
    forget_chat_job("approval-job")


def test_job_can_be_cancelled_while_waiting_for_approval():
    waiting = threading.Event()
    finished = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        waiting.set()
        wait_for_job_approval("approval-cancel-job", {"action": "computer_use"})
        return {"role": "assistant", "content": "unexpected"}

    start_chat_job(
        "approval-cancel-job", generate, lambda result: finished.set(),
        queue_key="approval-cancel-model",
    )
    assert waiting.wait(timeout=2)
    for _ in range(100):
        if get_chat_job("approval-cancel-job")["status"] == "awaiting_approval":
            break
        threading.Event().wait(0.01)

    assert cancel_chat_job("approval-cancel-job") is True
    assert finished.wait(timeout=2)
    assert get_chat_job("approval-cancel-job")["status"] == "cancelled"
    forget_chat_job("approval-cancel-job")


def test_restart_marks_active_job_as_checkpoint_resumable(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "restart-jobs.sqlite3"
    configure_job_store(database)
    with sqlite3.connect(database) as connection:
        connection.execute(
            """INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "interrupted", "running", "長文件分章生成", 41, "working", "", "", None,
                "[]", "model", datetime.now().isoformat(timespec="seconds"),
            ),
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    configure_job_store(database)
    snapshot = get_chat_job("interrupted")
    assert snapshot["status"] == "failed"
    assert snapshot["stage"] == "可從檢查點續跑"
    assert snapshot["error"] == "應用程式重新啟動造成任務中斷"
