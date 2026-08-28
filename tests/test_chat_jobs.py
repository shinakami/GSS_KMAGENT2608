import threading
import sqlite3
import time
from datetime import datetime

from src.bdbu_agent import chat_jobs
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


def test_completed_job_releases_artifact_binary_after_callback():
    completed = threading.Event()
    received = []

    def persist(result):
        received.append(result)
        completed.set()

    start_chat_job(
        "binary-release-job",
        lambda report, cancelled, register: {
            "role": "assistant",
            "content": "done",
            "artifact": {"name": "large.bin", "data": b"x" * 1024},
        },
        persist,
    )
    assert completed.wait(timeout=2)
    for _ in range(200):
        snapshot = get_chat_job("binary-release-job")
        if snapshot and snapshot["status"] == "complete":
            break
        time.sleep(0.005)

    assert received[0]["artifact"]["data"] == b"x" * 1024
    metadata = snapshot["result"]["artifact"]["data"]
    assert metadata["binary_omitted"] is True
    assert metadata["size"] == 1024
    assert len(metadata["sha256"]) == 64
    forget_chat_job("binary-release-job")


def test_partial_text_is_hard_capped(monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(chat_jobs, "_PARTIAL_TEXT_LIMIT", 5)

    def generate(report, cancelled, register):
        report("0123456789")
        entered.set()
        release.wait(timeout=2)
        return {"role": "assistant", "content": "done"}

    start_chat_job("partial-cap-job", generate, lambda result: None)
    assert entered.wait(timeout=2)
    assert get_chat_job("partial-cap-job")["partial_text"] == "56789"
    release.set()
    forget_chat_job("partial-cap-job")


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
            "approval-job",
            {
                "action": "run_python",
                "summary": "execute test",
                "arguments": {"code": {"redacted": True}},
                "preview": {"language": "python", "content": "secret_source = 1"},
            },
            approval_owner="approval-test-session",
        )
        return {"role": "assistant", "content": str(approved)}

    start_chat_job("approval-job", generate, lambda result: finished.set(), queue_key="approval-model")
    assert waiting.wait(timeout=2)
    for _ in range(100):
        if get_chat_job(
            "approval-job", approval_owner="approval-test-session"
        )["status"] == "awaiting_approval":
            break
        threading.Event().wait(0.01)
    approval_snapshot = get_chat_job(
        "approval-job", approval_owner="approval-test-session"
    )
    assert approval_snapshot["approval_request"]["action"] == "run_python"
    assert approval_snapshot["approval_request"]["preview"]["content"] == "secret_source = 1"
    assert resolve_job_approval(
        "approval-job", True, approval_owner="approval-test-session"
    ) is True
    assert finished.wait(timeout=2)
    run = get_agent_run("approval-job")
    approval_items = [item for item in run["items"] if item["type"] == "approval_request"]
    assert "secret_source = 1" not in str(approval_items)
    forget_chat_job("approval-job")


def test_job_can_be_cancelled_while_waiting_for_approval():
    waiting = threading.Event()
    finished = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        waiting.set()
        wait_for_job_approval(
            "approval-cancel-job",
            {"action": "computer_use"},
            approval_owner="cancel-test-session",
        )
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
            """INSERT INTO jobs(
               job_id,status,stage,progress,detail,partial_text,live_output,error,
               events_json,queue_key,updated_at,worker_id,heartbeat_at,lease_expires_at,
               conversation_id,callback_state)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "interrupted", "running", "長文件分章生成", 41, "working", "", "", None,
                "[]", "model", datetime.now().isoformat(timespec="seconds"),
                "dead-worker", time.time() - 60, time.time() - 30, "knowledge_messages",
                "pending",
            ),
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    configure_job_store(database)
    snapshot = get_chat_job("interrupted")
    assert snapshot["status"] == "failed"
    assert snapshot["stage"] == "可從檢查點續跑"
    assert snapshot["error"] == "執行程序中斷或租約過期"


def test_legacy_jobs_database_is_migrated_without_losing_completed_rows(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "legacy-jobs.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY, status TEXT NOT NULL, stage TEXT NOT NULL,
                progress INTEGER NOT NULL, detail TEXT NOT NULL, partial_text TEXT NOT NULL,
                live_output TEXT NOT NULL, error TEXT, events_json TEXT NOT NULL,
                queue_key TEXT NOT NULL, updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                "legacy-complete", "complete", "已完成", 100, "done", "answer", "", None,
                "[]", "model", datetime.now().isoformat(timespec="seconds"),
            ),
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    configure_job_store(database)
    snapshot = get_chat_job("legacy-complete")
    assert snapshot["status"] == "complete"
    assert snapshot["partial_text"] == "answer"
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
    assert {"worker_id", "lease_expires_at", "callback_state", "result_json"} <= columns


def test_restart_preserves_job_owned_by_another_live_worker(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "live-worker-jobs.sqlite3"
    configure_job_store(database)
    now = time.time()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO job_workers VALUES(?,?,?,?)",
            ("other-live-worker", 4567, now, now + 60),
        )
        connection.execute(
            """INSERT INTO jobs(
               job_id,status,stage,progress,detail,partial_text,live_output,error,
               events_json,queue_key,updated_at,worker_id,heartbeat_at,lease_expires_at,
               conversation_id,callback_state)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "still-running", "running", "模型生成", 20, "working", "", "", None,
                "[]", "model", datetime.now().isoformat(timespec="seconds"),
                "other-live-worker", now, now + 60, "knowledge_messages", "pending",
            ),
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    configure_job_store(database)
    assert get_chat_job("still-running")["status"] == "running"


def test_restart_recovers_completed_callback_from_conversation_receipt(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs
    from src.bdbu_agent.conversation_store import append_job_result, save_conversation

    database = tmp_path / "receipt-recovery.sqlite3"
    conversations = tmp_path / "conversations"
    configure_job_store(database)
    save_conversation(
        conversations,
        "chat",
        [{"role": "user", "content": "question", "job_id": "receipt-job"}],
    )
    append_job_result(
        conversations,
        "chat",
        "receipt-job",
        {"role": "assistant", "content": "answer"},
    )
    now = time.time()
    with sqlite3.connect(database) as connection:
        connection.execute(
            """INSERT INTO jobs(
               job_id,status,stage,progress,detail,partial_text,live_output,error,
               events_json,queue_key,updated_at,worker_id,heartbeat_at,lease_expires_at,
               conversation_id,conversation_store_dir,callback_state,terminal_status)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                "receipt-job", "running", "正在保存結果", 100, "committing", "", "", None,
                "[]", "model", datetime.now().isoformat(timespec="seconds"),
                "dead-worker", now - 60, now - 30, "chat", str(conversations),
                "prepared", "complete",
            ),
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    configure_job_store(database)
    snapshot = get_chat_job("receipt-job")
    assert snapshot["status"] == "complete"
    assert snapshot["callback_state"] == "applied"


def test_callback_failure_never_publishes_completed_run(tmp_path):
    configure_job_store(tmp_path / "callback-failure.sqlite3")

    def fail_callback(_result):
        raise RuntimeError("conversation commit failed")

    start_chat_job(
        "callback-failure",
        lambda report, cancelled, register: {"role": "assistant", "content": "done"},
        fail_callback,
    )
    for _ in range(200):
        snapshot = get_chat_job("callback-failure")
        if snapshot and snapshot["status"] == "failed":
            break
        threading.Event().wait(0.01)
    assert snapshot["callback_state"] == "failed"
    assert get_agent_run("callback-failure")["status"] == "failed"


def test_queued_job_is_cancelled_before_worker_runs(monkeypatch):
    from src.bdbu_agent import chat_jobs

    pool = chat_jobs._BoundedDaemonPool(max_workers=1, max_queued=2)
    monkeypatch.setattr(chat_jobs, "_job_executor", pool)
    first_started = threading.Event()
    release_first = threading.Event()
    second_ran = threading.Event()
    second_saved = threading.Event()

    def first(report, cancelled, register):
        first_started.set()
        release_first.wait(timeout=3)
        return {"role": "assistant", "content": "first"}

    def second(report, cancelled, register):
        second_ran.set()
        return {"role": "assistant", "content": "second"}

    start_chat_job("pool-first", first, lambda result: None)
    assert first_started.wait(timeout=2)
    start_chat_job("pool-second", second, lambda result: second_saved.set())
    assert cancel_chat_job("pool-second") is True
    assert second_saved.wait(timeout=1)
    assert get_chat_job("pool-second")["status"] == "cancelled"
    assert not second_ran.is_set()
    release_first.set()


def test_bounded_pool_rejects_excess_pending_jobs(monkeypatch):
    from src.bdbu_agent import chat_jobs

    pool = chat_jobs._BoundedDaemonPool(max_workers=1, max_queued=1)
    monkeypatch.setattr(chat_jobs, "_job_executor", pool)
    started = threading.Event()
    release = threading.Event()

    def blocking(report, cancelled, register):
        started.set()
        release.wait(timeout=3)
        return {"role": "assistant", "content": "done"}

    start_chat_job("bounded-active", blocking, lambda result: None)
    assert started.wait(timeout=2)
    start_chat_job("bounded-waiting", blocking, lambda result: None)
    third = start_chat_job("bounded-rejected", blocking, lambda result: None)
    assert third.status == "failed"
    assert "佇列已滿" in third.stage
    assert third.future is None
    third.terminal_monotonic = 0.0
    monkeypatch.setattr(chat_jobs, "_MEMORY_RETENTION_SECONDS", 0.0)
    chat_jobs._cleanup_terminal_memory_jobs()
    assert "bounded-rejected" not in chat_jobs._jobs
    cancel_chat_job("bounded-waiting")
    release.set()


def test_cancelled_pending_job_immediately_releases_queue_capacity(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    configure_job_store(tmp_path / "cancel-capacity.sqlite3")
    pool = chat_jobs._BoundedDaemonPool(max_workers=1, max_queued=1)
    monkeypatch.setattr(chat_jobs, "_job_executor", pool)
    started = threading.Event()
    release = threading.Event()

    def blocking(report, cancelled, register):
        started.set()
        release.wait(timeout=3)
        if cancelled():
            raise ChatJobCancelled()
        return {"role": "assistant", "content": "done"}

    start_chat_job("capacity-active", blocking, lambda _result: None)
    assert started.wait(timeout=2)
    start_chat_job("capacity-cancelled", blocking, lambda _result: None)
    assert cancel_chat_job("capacity-cancelled") is True
    replacement = start_chat_job("capacity-replacement", blocking, lambda _result: None)
    assert replacement.status != "failed"
    assert cancel_chat_job("capacity-replacement") is True
    release.set()


def test_stale_worker_cannot_overwrite_newer_recovery_epoch(tmp_path):
    database = tmp_path / "fenced.sqlite3"
    configure_job_store(database)
    started = threading.Event()
    release = threading.Event()

    def generate(report, cancelled, register):
        started.set()
        release.wait(timeout=3)
        report("", stage="stale-progress", progress=20, detail="must be fenced")
        return {"role": "assistant", "content": "stale answer"}

    start_chat_job("fenced-job", generate, lambda _result: None)
    assert started.wait(timeout=2)
    with sqlite3.connect(database) as connection:
        epoch = connection.execute(
            "SELECT lease_epoch FROM jobs WHERE job_id='fenced-job'"
        ).fetchone()[0]
        connection.execute(
            """UPDATE jobs SET status='failed',stage='recovered',lease_epoch=lease_epoch+1,
               worker_id=NULL,lease_expires_at=NULL WHERE job_id='fenced-job'"""
        )
    with sqlite3.connect(tmp_path / "agent_runs.sqlite3") as connection:
        connection.execute(
            "UPDATE agent_runs SET status='failed' WHERE run_id='fenced-job'"
        )
    release.set()
    for _ in range(200):
        snapshot = get_chat_job("fenced-job")
        if snapshot and snapshot["status"] == "failed":
            break
        time.sleep(0.01)
    with sqlite3.connect(database) as connection:
        durable = connection.execute(
            "SELECT status,stage,lease_epoch FROM jobs WHERE job_id='fenced-job'"
        ).fetchone()
    assert durable == ("failed", "recovered", epoch + 1)
    with sqlite3.connect(tmp_path / "agent_runs.sqlite3") as connection:
        assert connection.execute(
            "SELECT status FROM agent_runs WHERE run_id='fenced-job'"
        ).fetchone()[0] == "failed"


def test_cancel_wins_when_generator_ignores_signal_until_return(tmp_path):
    configure_job_store(tmp_path / "cancel-cas.sqlite3")
    started = threading.Event()
    release = threading.Event()
    saved = []

    def generate(report, cancelled, register):
        started.set()
        release.wait(timeout=3)
        return {"role": "assistant", "content": "must not commit"}

    start_chat_job("cancel-cas", generate, saved.append)
    assert started.wait(timeout=2)
    assert cancel_chat_job("cancel-cas") is True
    release.set()
    for _ in range(200):
        snapshot = get_chat_job("cancel-cas")
        if snapshot and snapshot["status"] in {"cancelled", "failed"}:
            break
        time.sleep(0.01)
    assert snapshot["status"] == "cancelled"
    assert "must not commit" not in str(saved)


def test_cancel_handler_runs_even_when_cancelling_state_cannot_persist(
    tmp_path, monkeypatch
):
    from src.bdbu_agent import chat_jobs

    configure_job_store(tmp_path / "cancel-persist-error.sqlite3")
    started = threading.Event()
    released = threading.Event()
    handler_called = threading.Event()

    def generate(report, cancelled, register):
        register(lambda: (handler_called.set(), released.set()))
        started.set()
        released.wait(timeout=3)
        if cancelled():
            raise ChatJobCancelled()
        return {"role": "assistant", "content": "unexpected"}

    start_chat_job("cancel-persist-error", generate, lambda _result: None)
    assert started.wait(timeout=2)
    original_persist = chat_jobs._persist_job

    def fail_cancelling(job_id, candidate, queue_key, **kwargs):
        if candidate.status == "cancelling":
            raise sqlite3.OperationalError("disk busy")
        return original_persist(job_id, candidate, queue_key, **kwargs)

    monkeypatch.setattr(chat_jobs, "_persist_job", fail_cancelling)
    assert cancel_chat_job("cancel-persist-error") is True
    assert handler_called.wait(timeout=1)


def test_unexpected_base_exception_becomes_terminal_failure(tmp_path):
    configure_job_store(tmp_path / "base-exception.sqlite3")

    def generate(report, cancelled, register):
        raise SystemExit("worker escaped")

    start_chat_job("base-exception", generate, lambda _result: None)
    for _ in range(200):
        snapshot = get_chat_job("base-exception")
        if snapshot and snapshot["status"] == "failed":
            break
        time.sleep(0.01)
    assert snapshot["status"] == "failed"
    assert "SystemExit" in snapshot["error"]


def test_durable_approval_keeps_only_redacted_request(tmp_path):
    database = tmp_path / "approval-redaction.sqlite3"
    configure_job_store(database)
    waiting = threading.Event()

    def generate(report, cancelled, register):
        waiting.set()
        wait_for_job_approval(
            "approval-redaction",
            {
                "action": "run_python",
                "summary": "review",
                "arguments": {"code": {"redacted": True, "sha256": "abc"}},
                "preview": {"language": "python", "content": "TOP_SECRET_SOURCE"},
            },
            approval_owner="redaction-test-session",
        )
        return {"role": "assistant", "content": "done"}

    start_chat_job("approval-redaction", generate, lambda _result: None)
    assert waiting.wait(timeout=2)
    for _ in range(200):
        if get_chat_job("approval-redaction")["status"] == "awaiting_approval":
            break
        time.sleep(0.01)
    with sqlite3.connect(database) as connection:
        durable = connection.execute(
            "SELECT approval_request_json FROM jobs WHERE job_id='approval-redaction'"
        ).fetchone()[0]
    assert "TOP_SECRET_SOURCE" not in durable
    assert '"redacted": true' in durable
    assert resolve_job_approval(
        "approval-redaction", False, approval_owner="redaction-test-session"
    ) is True


def test_concurrent_job_store_migration_is_serialized(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "concurrent-migration.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,status TEXT NOT NULL,stage TEXT NOT NULL,
                progress INTEGER NOT NULL,detail TEXT NOT NULL,partial_text TEXT NOT NULL,
                live_output TEXT NOT NULL,error TEXT,events_json TEXT NOT NULL,
                queue_key TEXT NOT NULL,updated_at TEXT NOT NULL
            )"""
        )
    monkeypatch.setattr(chat_jobs, "_store_path", None)
    errors = []
    barrier = threading.Barrier(4)

    def configure():
        try:
            barrier.wait(timeout=2)
            configure_job_store(database)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=configure) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert errors == []
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
    assert {"lease_epoch", "approval_request_json", "approval_decision"} <= columns


def test_job_store_connection_is_really_closed_on_windows(tmp_path):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "close-check.sqlite3"
    with chat_jobs._connect_job_store(database) as connection:
        connection.execute("CREATE TABLE close_check(value INTEGER)")
    database.unlink()
    assert not database.exists()


def test_job_store_reinitializes_if_same_path_database_is_replaced(tmp_path):
    database = tmp_path / "replaceable-jobs.sqlite3"
    configure_job_store(database)
    database.unlink()
    database.touch()

    configure_job_store(database)
    with sqlite3.connect(database) as connection:
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {"jobs", "job_workers"} <= tables


def test_terminal_job_memory_is_bounded_but_durable_snapshot_remains(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    configure_job_store(tmp_path / "memory-retention.sqlite3")
    completed = threading.Event()
    start_chat_job(
        "memory-retention",
        lambda report, cancelled, register: {"role": "assistant", "content": "done"},
        lambda _result: completed.set(),
    )
    assert completed.wait(timeout=2)
    job = chat_jobs._jobs["memory-retention"]
    # The completion callback runs just before the pool Future publishes its
    # result.  Retention intentionally keeps an entry until that Future is
    # terminal so no worker/lease bookkeeping can be detached mid-finalize.
    assert job.future is not None
    job.future.result(timeout=2)
    job.terminal_monotonic = 0.0
    monkeypatch.setattr(chat_jobs, "_MEMORY_RETENTION_SECONDS", 0.0)
    chat_jobs._cleanup_terminal_memory_jobs()
    assert "memory-retention" not in chat_jobs._jobs
    assert get_chat_job("memory-retention")["status"] == "complete"


def test_retention_preserves_conversation_references_and_prunes_unreferenced(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs
    from src.bdbu_agent.conversation_store import append_job_result, save_conversation

    database = tmp_path / "retention.sqlite3"
    conversations = tmp_path / "conversations"
    configure_job_store(database)
    save_conversation(
        conversations,
        "chat",
        [{"role": "user", "content": "question", "job_id": "referenced-old"}],
    )
    referenced_done = threading.Event()
    unreferenced_done = threading.Event()
    referenced_job = start_chat_job(
        "referenced-old",
        lambda report, cancelled, register: {"role": "assistant", "content": "answer"},
        lambda result: (
            append_job_result(conversations, "chat", "referenced-old", result),
            referenced_done.set(),
        ),
        conversation_id="chat",
        conversation_store_dir=conversations,
    )
    unreferenced_job = start_chat_job(
        "unreferenced-old",
        lambda report, cancelled, register: {"role": "assistant", "content": "maintenance"},
        lambda _result: unreferenced_done.set(),
    )
    assert referenced_done.wait(timeout=2)
    assert unreferenced_done.wait(timeout=2)
    assert referenced_job.future is not None
    assert unreferenced_job.future is not None
    referenced_job.future.result(timeout=2)
    unreferenced_job.future.result(timeout=2)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE jobs SET terminal_at='2000-01-01T00:00:00',updated_at='2000-01-01T00:00:00'"
        )
    with sqlite3.connect(tmp_path / "agent_runs.sqlite3") as connection:
        connection.execute(
            "UPDATE agent_runs SET updated_at='2000-01-01T00:00:00' "
            "WHERE run_id IN ('referenced-old','unreferenced-old')"
        )
    monkeypatch.setattr(chat_jobs, "_DATABASE_RETENTION_DAYS", 1)
    chat_jobs._last_retention_run.pop(database.resolve(), None)
    chat_jobs._prune_terminal_job_records(database.resolve())
    with sqlite3.connect(database) as connection:
        remaining = {
            row[0] for row in connection.execute(
                "SELECT job_id FROM jobs WHERE job_id IN ('referenced-old','unreferenced-old')"
            )
        }
    assert remaining == {"referenced-old"}
    with sqlite3.connect(tmp_path / "agent_runs.sqlite3") as connection:
        remaining_runs = {
            row[0] for row in connection.execute(
                "SELECT run_id FROM agent_runs "
                "WHERE run_id IN ('referenced-old','unreferenced-old')"
            )
        }
    assert remaining_runs == {"referenced-old"}


def test_expired_approval_fails_closed_and_clears_exact_preview(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    database = tmp_path / "approval-expiry.sqlite3"
    configure_job_store(database)
    monkeypatch.setattr(chat_jobs, "_APPROVAL_TTL_SECONDS", 0.05)
    decisions = []

    def generate(report, cancelled, register):
        decisions.append(wait_for_job_approval(
            "approval-expiry",
            {
                "action": "run_python",
                "arguments": {"code": {"redacted": True}},
                "preview": {"content": "EXACT_SECRET"},
            },
            approval_owner="expiry-test-session",
        ))
        return {"role": "assistant", "content": "done"}

    start_chat_job("approval-expiry", generate, lambda _result: None)
    for _ in range(300):
        snapshot = get_chat_job("approval-expiry")
        if snapshot and snapshot["status"] == "complete":
            break
        time.sleep(0.01)
    assert decisions == [False]
    assert chat_jobs._jobs["approval-expiry"].approval_request is None
    with sqlite3.connect(database) as connection:
        decision, expires = connection.execute(
            "SELECT approval_decision,approval_expires_at FROM jobs WHERE job_id='approval-expiry'"
        ).fetchone()
    assert decision == 0
    assert expires is None


def test_approval_is_bound_to_originating_session_and_first_decision_wins(tmp_path):
    database = tmp_path / "approval-owner.sqlite3"
    configure_job_store(database)
    finished = threading.Event()
    decisions = []

    def generate(report, cancelled, register):
        decisions.append(wait_for_job_approval(
            "approval-owner",
            {
                "action": "run_python",
                "arguments": {"code": {"redacted": True}},
                "preview": {"content": "SESSION_ONLY_SOURCE"},
            },
            approval_owner="origin-session-secret",
        ))
        return {"role": "assistant", "content": "done"}

    start_chat_job("approval-owner", generate, lambda _result: finished.set())
    for _ in range(200):
        snapshot = get_chat_job("approval-owner", approval_owner="other-session")
        if snapshot and snapshot["status"] == "awaiting_approval":
            break
        time.sleep(0.01)
    assert snapshot["approval_local"] is False
    assert "SESSION_ONLY_SOURCE" not in str(snapshot["approval_request"])
    assert resolve_job_approval(
        "approval-owner", True, approval_owner="other-session"
    ) is False
    assert resolve_job_approval(
        "approval-owner", True, approval_owner="origin-session-secret"
    ) is True
    # A second actor/decision cannot overwrite the first committed decision.
    assert resolve_job_approval(
        "approval-owner", False, approval_owner="origin-session-secret"
    ) is False
    assert finished.wait(timeout=2)
    assert decisions == [True]
    with sqlite3.connect(database) as connection:
        stored_owner = connection.execute(
            "SELECT approval_owner FROM jobs WHERE job_id='approval-owner'"
        ).fetchone()[0]
    assert stored_owner != "origin-session-secret"


def test_approval_persist_failure_wakes_waiter_with_rejection(tmp_path, monkeypatch):
    from src.bdbu_agent import chat_jobs

    configure_job_store(tmp_path / "approval-persist-failure.sqlite3")
    decisions = []
    finished = threading.Event()

    def generate(report, cancelled, register):
        decisions.append(wait_for_job_approval(
            "approval-persist-failure",
            {"action": "run_python", "preview": {"content": "dangerous"}},
            approval_owner="persist-test-session",
        ))
        return {"role": "assistant", "content": "done"}

    job = start_chat_job(
        "approval-persist-failure", generate, lambda _result: finished.set()
    )
    for _ in range(200):
        if get_chat_job(
            "approval-persist-failure", approval_owner="persist-test-session"
        )["status"] == "awaiting_approval":
            break
        time.sleep(0.01)
    original_persist = chat_jobs._persist_job

    def reject_true_decision(job_id, candidate, queue_key, **kwargs):
        if candidate.approval_decision is True:
            raise sqlite3.OperationalError("audit database unavailable")
        return original_persist(job_id, candidate, queue_key, **kwargs)

    monkeypatch.setattr(chat_jobs, "_persist_job", reject_true_decision)
    assert resolve_job_approval(
        "approval-persist-failure",
        True,
        approval_owner="persist-test-session",
    ) is False
    assert finished.wait(timeout=2)
    assert decisions == [False]
    assert job.approval_event.is_set()
