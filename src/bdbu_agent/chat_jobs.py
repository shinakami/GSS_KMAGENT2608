"""Background jobs that survive Streamlit page reruns and workspace switches."""

from __future__ import annotations

import threading
import hashlib
import hmac
import json
import os
import queue
import sqlite3
import time
import uuid
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .response_protocol import ItemType, ResponseItem, RunEvent, RunStatus, RunStore


class ChatJobCancelled(InterruptedError):
    """Raised when a user intentionally stops a generation."""


class ChatJobLeaseLost(RuntimeError):
    """Raised when a stale worker attempts to publish after being fenced out."""


@dataclass
class ChatJob:
    status: str = "queued"
    partial_text: str = ""
    result: dict | None = None
    error: str | None = None
    stage: str = "準備工作"
    progress: int = 0
    detail: str = "正在建立背景任務"
    events: list[dict] = field(default_factory=list)
    live_output: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    cancel_handler: Callable[[], None] | None = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    last_persisted: float = field(default=0.0, repr=False)
    queue_key: str = field(default="default", repr=False)
    approval_request: dict | None = None
    approval_record: dict | None = field(default=None, repr=False)
    approval_decision: bool | None = field(default=None, repr=False)
    approval_event: threading.Event = field(default_factory=threading.Event, repr=False)
    on_complete: Callable[[dict], None] | None = field(default=None, repr=False)
    future: Future | None = field(default=None, repr=False)
    worker_id: str = field(default="", repr=False)
    conversation_id: str = field(default="default", repr=False)
    conversation_store_dir: Path | None = field(default=None, repr=False)
    callback_state: str = field(default="pending", repr=False)
    terminal_status: str | None = field(default=None, repr=False)
    store_path: Path | None = field(default=None, repr=False)
    run_store: RunStore | None = field(default=None, repr=False)
    lease_epoch: int = field(default=0, repr=False)
    terminal_monotonic: float | None = field(default=None, repr=False)
    approval_expires_at: float | None = field(default=None, repr=False)
    approval_owner_hash: str | None = field(default=None, repr=False)


class _BoundedDaemonPool:
    """A fixed-size daemon worker pool with a bounded pending queue.

    ``ThreadPoolExecutor`` uses an unbounded work queue and its non-daemon
    workers can keep a process alive while a task is waiting for approval.  The
    app needs neither behavior, so this small pool exposes the same cancellable
    ``Future`` contract while bounding both concurrency and queued work.
    """

    def __init__(self, max_workers: int, max_queued: int):
        self.max_workers = max(1, int(max_workers))
        self.max_queued = max(1, int(max_queued))
        self._pending: deque[tuple[Future, Callable[[], Any]]] = deque()
        self._condition = threading.Condition()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()

    def _ensure_started(self) -> None:
        with self._lock:
            if self._threads:
                return
            for index in range(self.max_workers):
                thread = threading.Thread(
                    target=self._worker,
                    name=f"bdbu-job-worker-{index + 1}",
                    daemon=True,
                )
                thread.start()
                self._threads.append(thread)

    def submit(self, callback: Callable[[], Any]) -> Future:
        self._ensure_started()
        future = _PoolFuture(self._remove_cancelled)
        with self._condition:
            if len(self._pending) >= self.max_queued:
                raise queue.Full
            self._pending.append((future, callback))
            self._condition.notify()
        return future

    def _remove_cancelled(self, future: Future) -> None:
        """Remove a cancelled pending item immediately and release capacity."""
        with self._condition:
            for index, (candidate, _callback) in enumerate(self._pending):
                if candidate is future:
                    del self._pending[index]
                    self._condition.notify_all()
                    break

    def _worker(self) -> None:
        while True:
            with self._condition:
                while not self._pending:
                    self._condition.wait()
                future, callback = self._pending.popleft()
                self._condition.notify_all()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(callback())
            except BaseException as exc:  # Future must retain unexpected worker failures.
                future.set_exception(exc)
            finally:
                # Do not retain a potentially large job closure while idle.
                del callback


class _PoolFuture(Future):
    """Future whose cancellation also removes its pending queue entry."""

    def __init__(self, on_cancel: Callable[[Future], None]):
        super().__init__()
        self._on_cancel = on_cancel

    def cancel(self) -> bool:
        cancelled = super().cancel()
        if cancelled:
            self._on_cancel(self)
        return cancelled


_jobs: dict[str, ChatJob] = {}
_jobs_lock = threading.Lock()
_store_path: Path | None = None
_run_store: RunStore | None = None
_known_store_paths: set[Path] = set()
_known_store_paths_lock = threading.Lock()
_worker_id = f"{os.getpid()}-{uuid.uuid4().hex}"
_worker_heartbeat_started = False
_worker_heartbeat_lock = threading.Lock()
_job_store_config_lock = threading.RLock()
_JOB_LEASE_SECONDS = max(15.0, float(os.getenv("BDBU_JOB_LEASE_SECONDS", "45")))
_JOB_HEARTBEAT_SECONDS = max(2.0, min(_JOB_LEASE_SECONDS / 3, 10.0))
_APPROVAL_TTL_SECONDS = max(60.0, float(os.getenv("BDBU_APPROVAL_TTL_SECONDS", "1800")))
_MEMORY_RETENTION_SECONDS = max(60.0, float(os.getenv("BDBU_JOB_MEMORY_RETENTION_SECONDS", "600")))
_DATABASE_RETENTION_DAYS = max(1, int(os.getenv("BDBU_JOB_RETENTION_DAYS", "30")))
_PARTIAL_TEXT_LIMIT = max(
    20_000, int(os.getenv("BDBU_JOB_PARTIAL_TEXT_CHARS", "100000"))
)
_last_retention_run: dict[Path, float] = {}
_job_executor = _BoundedDaemonPool(
    max_workers=max(1, int(os.getenv("BDBU_JOB_WORKERS", "4"))),
    max_queued=max(1, int(os.getenv("BDBU_JOB_MAX_QUEUED", "64"))),
)

_ACTIVE_JOB_STATUSES = {
    "queued", "running", "awaiting_approval", "cancelling", "committing"
}


def _protocol_status(status: str) -> str:
    return {
        "complete": RunStatus.COMPLETED,
        "cancelled": RunStatus.CANCELLED,
        "awaiting_approval": RunStatus.AWAITING_APPROVAL,
        "cancelling": RunStatus.CANCELLING,
        "failed": RunStatus.FAILED,
        "running": RunStatus.RUNNING,
        "committing": RunStatus.RUNNING,
    }.get(status, RunStatus.QUEUED)


@contextmanager
def _connect_job_store(path: Path):
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        if connection.in_transaction:
            connection.commit()
    except BaseException:
        if connection.in_transaction:
            connection.rollback()
        raise
    finally:
        connection.close()


def _ensure_job_columns(connection: sqlite3.Connection) -> None:
    """Migrate older job databases in-place without dropping user history."""
    columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
    additions = {
        "worker_id": "TEXT",
        "heartbeat_at": "REAL",
        "lease_expires_at": "REAL",
        "conversation_id": "TEXT NOT NULL DEFAULT 'default'",
        "conversation_store_dir": "TEXT",
        "result_json": "TEXT",
        "callback_state": "TEXT NOT NULL DEFAULT 'pending'",
        "terminal_status": "TEXT",
        "terminal_at": "TEXT",
        "lease_epoch": "INTEGER NOT NULL DEFAULT 0",
        "approval_request_json": "TEXT",
        "approval_decision": "INTEGER",
        "approval_owner": "TEXT",
        "approval_expires_at": "REAL",
    }
    for name, definition in additions.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE jobs ADD COLUMN {name} {definition}")


def _job_store_schema_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with _connect_job_store(path) as connection:
            tables = {
                row[0] for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not {"jobs", "job_workers"}.issubset(tables):
                return False
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(jobs)")
            }
            return {"lease_epoch", "approval_owner", "approval_expires_at"}.issubset(columns)
    except (OSError, sqlite3.Error):
        return False


def _heartbeat_store(path: Path) -> None:
    now = time.time()
    with _connect_job_store(path) as connection:
        connection.execute(
            """INSERT INTO job_workers(worker_id,pid,heartbeat_at,lease_expires_at)
               VALUES(?,?,?,?) ON CONFLICT(worker_id) DO UPDATE SET
               pid=excluded.pid,heartbeat_at=excluded.heartbeat_at,
               lease_expires_at=excluded.lease_expires_at""",
            (_worker_id, os.getpid(), now, now + _JOB_LEASE_SECONDS),
        )


def _renew_live_job_leases(path: Path) -> None:
    """Renew only jobs whose own Future is still alive and owned by this epoch."""
    with _jobs_lock:
        candidates = list(_jobs.items())
    live: list[tuple[float, float, str, int]] = []
    now = time.time()
    for job_id, job in candidates:
        if job.store_path != path:
            continue
        future = job.future
        if future is None or future.done():
            continue
        with job.lock:
            if job.status not in _ACTIVE_JOB_STATUSES:
                continue
            live.append((now, now + _JOB_LEASE_SECONDS, job_id, job.lease_epoch))
    if not live:
        return
    with _connect_job_store(path) as connection:
        connection.executemany(
            """UPDATE jobs SET heartbeat_at=?,lease_expires_at=?
               WHERE job_id=? AND lease_epoch=? AND worker_id=?
               AND status IN ('queued','running','awaiting_approval','cancelling','committing')""",
            [(*values, _worker_id) for values in live],
        )


def _cleanup_terminal_memory_jobs() -> None:
    now = time.monotonic()
    with _jobs_lock:
        candidates = list(_jobs.items())
    expired: list[tuple[str, ChatJob]] = []
    for job_id, job in candidates:
        future = job.future
        # Queue-rejected jobs never receive a Future, but they are already a
        # durable terminal record and must not remain in memory forever.
        if future is not None and not future.done():
            continue
        with job.lock:
            if job.status not in {"complete", "cancelled", "failed"}:
                continue
            if job.terminal_monotonic is None:
                job.terminal_monotonic = now
            if now - job.terminal_monotonic >= _MEMORY_RETENTION_SECONDS:
                job.approval_request = None
                expired.append((job_id, job))
    if expired:
        with _jobs_lock:
            for job_id, expected in expired:
                if _jobs.get(job_id) is expected:
                    _jobs.pop(job_id, None)


def _prune_terminal_job_records(path: Path) -> None:
    """Prune only old terminal records no longer referenced by a conversation."""
    now_mono = time.monotonic()
    if now_mono - _last_retention_run.get(path, 0.0) < 3600:
        return
    _last_retention_run[path] = now_mono
    cutoff = (datetime.now() - timedelta(days=_DATABASE_RETENTION_DAYS)).isoformat(
        timespec="seconds"
    )
    with _connect_job_store(path) as connection:
        rows = connection.execute(
            """SELECT job_id,conversation_id,conversation_store_dir FROM jobs
               WHERE status IN ('complete','cancelled','failed')
               AND COALESCE(terminal_at,updated_at)<? LIMIT 250""",
            (cutoff,),
        ).fetchall()
    removable: list[str] = []
    for row in rows:
        referenced = False
        if row["conversation_store_dir"]:
            try:
                from .conversation_store import conversation_references_job

                referenced = conversation_references_job(
                    Path(row["conversation_store_dir"]),
                    str(row["conversation_id"]),
                    str(row["job_id"]),
                )
            except (OSError, TypeError, ValueError):
                # Fail closed: an unreadable conversation must not cause data loss.
                referenced = True
        if not referenced:
            removable.append(str(row["job_id"]))
    if removable:
        placeholders = ",".join("?" for _ in removable)
        with _connect_job_store(path) as connection:
            connection.execute(
                f"""DELETE FROM jobs WHERE job_id IN ({placeholders})
                    AND status IN ('complete','cancelled','failed')
                    AND COALESCE(terminal_at,updated_at)<?""",
                (*removable, cutoff),
            )
    run_path = path.with_name("agent_runs.sqlite3")
    if run_path.exists():
        try:
            # sqlite3.Connection's own context manager commits/rolls back but
            # does not close the handle.  Reuse our closing context manager so
            # Windows can delete/replace the run ledger after retention.
            with _connect_job_store(run_path) as connection:
                connection.execute("ATTACH DATABASE ? AS jobdb", (str(path),))
                orphan_query = """SELECT runs.run_id FROM agent_runs AS runs
                    LEFT JOIN jobdb.jobs AS jobs ON jobs.job_id=runs.run_id
                    WHERE jobs.job_id IS NULL
                    AND COALESCE(runs.updated_at,runs.created_at)<?"""
                connection.execute(
                    f"DELETE FROM run_items WHERE run_id IN ({orphan_query})", (cutoff,)
                )
                connection.execute(
                    f"DELETE FROM run_events WHERE run_id IN ({orphan_query})", (cutoff,)
                )
                connection.execute(
                    f"DELETE FROM agent_runs WHERE run_id IN ({orphan_query})", (cutoff,)
                )
        except sqlite3.Error:
            # The next sweep independently discovers run rows absent from jobs,
            # including rows orphaned by a crash after the jobs commit.
            pass


def _heartbeat_loop() -> None:
    while True:
        with _known_store_paths_lock:
            store_paths = list(_known_store_paths)
        for path in store_paths:
            try:
                _heartbeat_store(path)
                _renew_live_job_leases(path)
                _prune_terminal_job_records(path)
            except (OSError, sqlite3.Error):
                continue
        _cleanup_terminal_memory_jobs()
        time.sleep(_JOB_HEARTBEAT_SECONDS)


def _start_worker_heartbeat() -> None:
    global _worker_heartbeat_started
    with _worker_heartbeat_lock:
        if _worker_heartbeat_started:
            return
        _worker_heartbeat_started = True
        threading.Thread(
            target=_heartbeat_loop,
            name="bdbu-job-heartbeat",
            daemon=True,
        ).start()


def _recover_stale_jobs(path: Path) -> list[tuple[str, str]]:
    """Fail only jobs whose owning worker lease has actually expired."""
    now = time.time()
    recovered: list[tuple[str, str]] = []
    with _connect_job_store(path) as connection:
        rows = connection.execute(
            """SELECT job_id,callback_state,terminal_status,conversation_id,
                      conversation_store_dir,worker_id,lease_epoch FROM jobs
               WHERE status IN ('queued','running','awaiting_approval','cancelling','committing')
               AND (
                   worker_id IS NULL OR lease_expires_at IS NULL OR lease_expires_at<?
                   OR NOT EXISTS (
                       SELECT 1 FROM job_workers workers
                       WHERE workers.worker_id=jobs.worker_id AND workers.lease_expires_at>=?
                   )
               )""",
            (now, now),
        ).fetchall()
        for row in rows:
            callback_applied = row["callback_state"] == "applied"
            if not callback_applied and row["callback_state"] == "prepared" and row["conversation_store_dir"]:
                try:
                    from .conversation_store import conversation_has_job_result

                    callback_applied = conversation_has_job_result(
                        Path(row["conversation_store_dir"]),
                        row["conversation_id"],
                        row["job_id"],
                    )
                except (OSError, TypeError, ValueError):
                    callback_applied = False
            if callback_applied and row["terminal_status"] in {
                "complete", "cancelled"
            }:
                status = row["terminal_status"]
                stage = "已完成" if status == "complete" else "已停止"
                detail = "已從完成提交紀錄恢復任務終態"
                error = None
            else:
                status = "failed"
                stage = "可從檢查點續跑"
                detail = "原執行程序租約已過期，請從最後一個安全檢查點續跑"
                error = "執行程序中斷或租約過期"
            updated = connection.execute(
                """UPDATE jobs SET status=?,stage=?,detail=?,error=?,callback_state=?,terminal_at=?,
                   lease_epoch=lease_epoch+1,worker_id=NULL,heartbeat_at=NULL,lease_expires_at=NULL,
                   approval_decision=CASE
                       WHEN status='awaiting_approval' AND approval_decision IS NULL THEN 0
                       ELSE approval_decision END,
                   approval_expires_at=NULL
                   WHERE job_id=? AND lease_epoch=?
                   AND status IN ('queued','running','awaiting_approval','cancelling','committing')
                   AND (
                       worker_id IS NULL OR lease_expires_at IS NULL OR lease_expires_at<?
                       OR NOT EXISTS (
                           SELECT 1 FROM job_workers workers
                           WHERE workers.worker_id=jobs.worker_id AND workers.lease_expires_at>=?
                       )
                   )""",
                (
                    status,
                    stage,
                    detail,
                    error,
                    "applied" if callback_applied else row["callback_state"],
                    datetime.now().isoformat(timespec="seconds"),
                    row["job_id"],
                    row["lease_epoch"],
                    now,
                    now,
                ),
            )
            if updated.rowcount:
                recovered.append((row["job_id"], status))
        connection.execute("DELETE FROM job_workers WHERE lease_expires_at<?", (now,))
    return recovered


def configure_job_store(path: Path) -> None:
    """Enable durable progress without invalidating jobs owned by live workers."""
    global _store_path, _run_store
    resolved = Path(path).resolve()
    with _job_store_config_lock:
        if _store_path == resolved and _job_store_schema_ready(resolved):
            _heartbeat_store(resolved)
            _recover_stale_jobs(resolved)
            return
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with _connect_job_store(resolved) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY, status TEXT NOT NULL, stage TEXT NOT NULL,
                        progress INTEGER NOT NULL, detail TEXT NOT NULL, partial_text TEXT NOT NULL,
                        live_output TEXT NOT NULL, error TEXT, events_json TEXT NOT NULL,
                        queue_key TEXT NOT NULL, updated_at TEXT NOT NULL,
                        worker_id TEXT,heartbeat_at REAL,lease_expires_at REAL,
                        conversation_id TEXT NOT NULL DEFAULT 'default',conversation_store_dir TEXT,
                        result_json TEXT,callback_state TEXT NOT NULL DEFAULT 'pending',
                        terminal_status TEXT,terminal_at TEXT,lease_epoch INTEGER NOT NULL DEFAULT 0,
                        approval_request_json TEXT,approval_decision INTEGER,approval_owner TEXT,
                        approval_expires_at REAL
                    )"""
                )
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS job_workers(
                        worker_id TEXT PRIMARY KEY,pid INTEGER NOT NULL,
                        heartbeat_at REAL NOT NULL,lease_expires_at REAL NOT NULL
                    )"""
                )
                _ensure_job_columns(connection)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
        run_store = RunStore(resolved.with_name("agent_runs.sqlite3"))
        _store_path = resolved
        _run_store = run_store
        with _known_store_paths_lock:
            _known_store_paths.add(resolved)
        _heartbeat_store(resolved)
        recovered = _recover_stale_jobs(resolved)
        for job_id, status in recovered:
            current = run_store.get_run(job_id)
            if current is None or current.status == _protocol_status(status):
                continue
            run_store.append_event(job_id, RunEvent(
                "run.recovered" if status != "failed" else "run.interrupted",
                _protocol_status(status),
                "已恢復終態" if status != "failed" else "可從檢查點續跑",
                100 if status == "complete" else 0,
                "依工作程序租約安全回收任務狀態",
            ))
        _start_worker_heartbeat()


def _json_safe_snapshot(value: Any) -> Any:
    """Keep recoverable result metadata without duplicating artifact binaries in SQLite."""
    if isinstance(value, bytes):
        import hashlib

        return {
            "binary_omitted": True,
            "size": len(value),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe_snapshot(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_snapshot(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _durable_approval_request(request: dict | None) -> dict | None:
    """Persist only redacted approval metadata; exact code stays memory-only."""
    if not request:
        return None
    return {
        str(key): _json_safe_snapshot(value)
        for key, value in request.items()
        if key != "preview"
    }


def _approval_owner_digest(owner: str | None) -> str | None:
    if not owner:
        return None
    return hashlib.sha256(str(owner).encode("utf-8")).hexdigest()


def _persist_job(job_id: str, job: ChatJob, queue_key: str, *, force: bool = False) -> None:
    store_path = job.store_path or _store_path
    if store_path is None:
        return
    now = time.monotonic()
    if not force and now - job.last_persisted < 0.5:
        return
    wall_now = time.time()
    result_json = None
    if job.result is not None:
        result_json = json.dumps(_json_safe_snapshot(job.result), ensure_ascii=False)
    approval_json = None
    durable_approval = job.approval_record or _durable_approval_request(job.approval_request)
    if durable_approval is not None:
        approval_json = json.dumps(durable_approval, ensure_ascii=False)
    approval_decision = (
        None if job.approval_decision is None else int(bool(job.approval_decision))
    )
    with _connect_job_store(store_path) as connection:
        written = connection.execute(
            """INSERT INTO jobs(job_id,status,stage,progress,detail,partial_text,live_output,error,
               events_json,queue_key,updated_at,worker_id,heartbeat_at,lease_expires_at,
               conversation_id,conversation_store_dir,result_json,callback_state,
               terminal_status,terminal_at,lease_epoch,approval_request_json,
               approval_decision,approval_owner,approval_expires_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,stage=excluded.stage,
               progress=excluded.progress,detail=excluded.detail,partial_text=excluded.partial_text,
               live_output=excluded.live_output,error=excluded.error,events_json=excluded.events_json,
               queue_key=excluded.queue_key,updated_at=excluded.updated_at,
               worker_id=excluded.worker_id,heartbeat_at=excluded.heartbeat_at,
               lease_expires_at=excluded.lease_expires_at,
               conversation_id=excluded.conversation_id,
               conversation_store_dir=excluded.conversation_store_dir,
               result_json=excluded.result_json,
                callback_state=excluded.callback_state,terminal_status=excluded.terminal_status,
                terminal_at=excluded.terminal_at,
                approval_request_json=excluded.approval_request_json,
                approval_decision=excluded.approval_decision,
                approval_owner=excluded.approval_owner,
                approval_expires_at=excluded.approval_expires_at
                WHERE jobs.worker_id=excluded.worker_id
                AND jobs.lease_epoch=excluded.lease_epoch""",
            (
                job_id, job.status, job.stage, job.progress, job.detail,
                job.partial_text[-100000:], job.live_output, job.error,
                json.dumps(job.events, ensure_ascii=False), queue_key,
                datetime.now().isoformat(timespec="seconds"),
                job.worker_id or _worker_id, wall_now, wall_now + _JOB_LEASE_SECONDS,
                job.conversation_id,
                str(job.conversation_store_dir) if job.conversation_store_dir else None,
                result_json, job.callback_state,
                job.terminal_status,
                datetime.now().isoformat(timespec="seconds")
                if job.status in {"complete", "cancelled", "failed"} else None,
                job.lease_epoch,
                approval_json,
                approval_decision,
                job.approval_owner_hash if approval_json else None,
                job.approval_expires_at,
            ),
        )
        if written.rowcount != 1:
            raise ChatJobLeaseLost(
                f"job {job_id} lease epoch {job.lease_epoch} is no longer authoritative"
            )
    job.last_persisted = now


def _load_persisted_job(job_id: str) -> dict[str, Any] | None:
    if _store_path is None or not _store_path.exists():
        return None
    _recover_stale_jobs(_store_path)
    with _connect_job_store(_store_path) as connection:
        row = connection.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    if row is None:
        return None
    try:
        events = json.loads(row["events_json"])
    except (TypeError, ValueError):
        events = []
    try:
        result = json.loads(row["result_json"]) if row["result_json"] else None
    except (TypeError, ValueError):
        result = None
    try:
        approval_request = (
            json.loads(row["approval_request_json"])
            if row["approval_request_json"] else None
        )
    except (TypeError, ValueError):
        approval_request = None
    return {
        "status": row["status"], "partial_text": row["partial_text"], "result": result,
        "error": row["error"], "stage": row["stage"], "progress": row["progress"],
        "detail": row["detail"], "events": events, "live_output": row["live_output"],
        "callback_state": row["callback_state"],
        "approval_request": approval_request,
        "approval_local": False,
        "approval_owner": row["approval_owner"],
        "approval_expires_at": row["approval_expires_at"],
        "lease_epoch": row["lease_epoch"],
    }


def _record_result_items(run_store: RunStore | None, job_id: str, result: dict) -> None:
    if run_store is None:
        return
    run_store.append_item(job_id, ResponseItem(
        ItemType.ASSISTANT_MESSAGE,
        result.get("content", ""),
        role="assistant",
    ))
    for trace in result.get("tool_trace") or []:
        call_item = run_store.append_item(job_id, ResponseItem(
            ItemType.TOOL_CALL,
            None,
            metadata={"name": trace.get("tool"), "arguments": trace.get("arguments", {})},
        ))
        run_store.append_item(job_id, ResponseItem(
            ItemType.TOOL_RESULT,
            trace.get("result") or trace.get("error") or "",
            metadata={
                "tool_call_id": call_item.id,
                "name": trace.get("tool"),
                "is_error": bool(trace.get("error")),
            },
        ))
    for source in result.get("sources") or []:
        run_store.append_item(job_id, ResponseItem(
            ItemType.CITATION,
            None,
            metadata={
                "citation_id": source.get("citation_id"),
                "title": source.get("title"),
                "url": source.get("url"),
            },
        ))
    if result.get("citation_audit") or result.get("knowledge_audit"):
        run_store.append_item(job_id, ResponseItem(
            ItemType.VALIDATION_RESULT,
            {
                "citations": result.get("citation_audit"),
                "knowledge": result.get("knowledge_audit"),
            },
        ))
    artifacts = [result.get("artifact"), *(result.get("artifacts") or [])]
    for artifact in artifacts:
        if isinstance(artifact, dict):
            run_store.append_item(job_id, ResponseItem(
                ItemType.ARTIFACT,
                None,
                metadata={key: value for key, value in artifact.items() if key != "data"},
            ))


def _finalize_job(
    job_id: str,
    job: ChatJob,
    result: dict,
    *,
    status: str,
    event_type: str,
    run_status: str,
) -> None:
    """Commit callback first, then publish matching terminal states.

    The prepared result and callback phase are durable.  If the process dies
    after the callback returns but before the terminal status write, stale-job
    recovery can finish the intended terminal transition instead of declaring
    a successfully saved answer failed.
    """
    with job.lock:
        if status == "complete" and (
            job.cancel_event.is_set() or job.status in {"cancelling", "cancelled"}
        ):
            raise ChatJobCancelled()
        if job.status in {"complete", "cancelled", "failed"}:
            if job.status == status:
                return
            raise RuntimeError(f"job already reached terminal state: {job.status}")
        job.result = result
        job.callback_state = "prepared"
        job.terminal_status = status
        # This is the commit point. Cancellation is accepted before it and
        # rejected afterwards, so the UI cannot report a stop that is later
        # overwritten by a completed callback.
        job.status = "committing"
        job.stage = "正在保存結果" if status == "complete" else job.stage
        job.detail = "正在將回答與交付物提交至對話" if status == "complete" else job.detail
        _persist_job(job_id, job, job.queue_key, force=True)

    callback = job.on_complete
    if callback is not None:
        try:
            callback(result)
        except Exception:
            committed = False
            if job.conversation_store_dir is not None:
                try:
                    from .conversation_store import conversation_has_job_result

                    committed = conversation_has_job_result(
                        job.conversation_store_dir, job.conversation_id, job_id
                    )
                except (OSError, TypeError, ValueError):
                    committed = False
            if not committed:
                raise

    with job.lock:
        # The callback has externalized artifact bytes to the conversation
        # store. Keep only a bounded, persistence-safe snapshot in the job so
        # completed work in another workspace cannot retain large binaries.
        job.result = _json_safe_snapshot(result)
        job.callback_state = "applied"
        job.approval_request = None
        _persist_job(job_id, job, job.queue_key, force=True)
        job.status = status
        job.terminal_monotonic = time.monotonic()
        job.approval_expires_at = None
        if status == "complete":
            delivery = result.get("delivery_contract") if isinstance(result, dict) else None
            partial_delivery = isinstance(delivery, dict) and delivery.get("status") != "pass"
            job.stage = "部分完成" if partial_delivery else "已完成"
            job.progress = 100
            if partial_delivery:
                job.detail = (
                    f"正式交付 {int(delivery.get('delivered_count', 0) or 0)} / "
                    f"{int(delivery.get('expected_count', 0) or 0)} 份；請修復未完成項目"
                )
            else:
                job.detail = "回答與交付物已完成"
        _persist_job(job_id, job, job.queue_key, force=True)

    # The jobs table is authoritative.  A secondary ledger failure must never
    # turn an already committed answer into a failed user-visible task.
    try:
        _record_result_items(job.run_store, job_id, result)
        if job.run_store is not None:
            job.run_store.append_event(job_id, RunEvent(
                event_type, run_status, job.stage, job.progress, job.detail
            ))
    except Exception as exc:
        with job.lock:
            job.events.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "stage": "執行紀錄待同步",
                "progress": job.progress,
                "detail": str(exc),
                "kind": "warning",
            })
            _persist_job(job_id, job, job.queue_key, force=True)


def _handle_job_future_done(job_id: str, job: ChatJob, future: Future) -> None:
    """Publish an unexpected worker BaseException instead of renewing forever."""
    if future.cancelled():
        return
    try:
        failure = future.exception()
    except BaseException as exc:  # pragma: no cover - defensive Future implementation guard.
        failure = exc
    if failure is None:
        return
    with job.lock:
        if job.status not in _ACTIVE_JOB_STATUSES:
            return
        job.status = "failed"
        job.terminal_monotonic = time.monotonic()
        job.approval_request = None
        job.approval_expires_at = None
        job.terminal_status = "failed"
        job.callback_state = "failed"
        job.stage = "背景工作執行失敗"
        job.detail = f"{type(failure).__name__}: {failure}"
        job.error = job.detail
        authoritative = True
        try:
            _persist_job(job_id, job, job.queue_key, force=True)
        except ChatJobLeaseLost:
            authoritative = False
        except (OSError, sqlite3.Error):
            # Without a successful jobs-row commit we cannot prove this worker
            # still owns the epoch; fail closed and avoid ledger side effects.
            authoritative = False
        if authoritative and job.run_store is not None:
            try:
                job.run_store.append_event(job_id, RunEvent(
                    "run.failed", RunStatus.FAILED, job.stage, job.progress, job.detail
                ))
            except Exception:
                pass
    if not authoritative:
        with _jobs_lock:
            if _jobs.get(job_id) is job:
                _jobs.pop(job_id, None)


def start_chat_job(
    job_id: str,
    generate: Callable[[Callable[[str], None], Callable[[], bool], Callable[[Callable[[], None]], None]], dict],
    on_complete: Callable[[dict], None],
    *,
    queue_key: str = "default",
    conversation_id: str = "default",
    conversation_store_dir: Path | None = None,
    model: str = "",
    provider: str = "gss",
    input_items: list[ResponseItem | dict[str, Any]] | None = None,
) -> ChatJob:
    captured_store = _store_path
    captured_run_store = _run_store
    job = ChatJob(
        queue_key=queue_key,
        on_complete=on_complete,
        worker_id=_worker_id,
        conversation_id=conversation_id,
        conversation_store_dir=Path(conversation_store_dir).resolve()
        if conversation_store_dir is not None else None,
        store_path=captured_store,
        run_store=captured_run_store,
        lease_epoch=max(1, int.from_bytes(os.urandom(8), "big") & ((1 << 63) - 1)),
    )
    with _jobs_lock:
        _jobs[job_id] = job
    _persist_job(job_id, job, queue_key, force=True)
    if captured_run_store is not None:
        captured_run_store.create_run(
            job_id,
            conversation_id,
            model=model,
            provider=provider,
            metadata={"queue_key": queue_key},
            items=input_items or [],
        )

    def report(
        text: str = "",
        *,
        stage: str | None = None,
        progress: int | None = None,
        detail: str | None = None,
        kind: str = "output",
    ) -> None:
        with job.lock:
            event = None
            if text:
                job.partial_text = (job.partial_text + text)[-_PARTIAL_TEXT_LIMIT:]
                if kind == "output":
                    job.live_output = (job.live_output + text)[-20000:]
            if stage is not None:
                job.stage = stage
            if progress is not None:
                job.progress = max(job.progress, min(99, max(0, int(progress))))
            if detail is not None:
                job.detail = detail
            if stage is not None or detail is not None:
                candidate_event = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "stage": stage or job.stage,
                    "progress": job.progress,
                    "detail": detail or "",
                    "kind": kind,
                }
                if not job.events or any(candidate_event.get(key) != job.events[-1].get(key) for key in ("stage", "progress", "detail")):
                    job.events.append(candidate_event)
                    job.events = job.events[-120:]
                    event = candidate_event
            # Fence the authoritative jobs row before any secondary durable
            # ledger mutation.  A stale worker must not revert a recovered run
            # to running and only discover its lost epoch afterwards.
            _persist_job(job_id, job, queue_key, force=event is not None)
            if event is not None and job.run_store is not None:
                job.run_store.append_event(job_id, RunEvent(
                    type=f"run.{kind}",
                    status=_protocol_status(job.status),
                    stage=event["stage"],
                    progress=event["progress"],
                    detail=event["detail"],
                ))

    def register_cancel_handler(handler: Callable[[], None]) -> None:
        call_now = False
        with job.lock:
            job.cancel_handler = handler
            call_now = job.cancel_event.is_set()
        if call_now:
            handler()

    def run() -> None:
        try:
            with job.lock:
                if job.status == "cancelled":
                    return
                if job.cancel_event.is_set():
                    raise ChatJobCancelled()
                job.status = "running"
                job.stage = "模型佇列已取得執行權"
                job.detail = "開始執行背景任務"
                _persist_job(job_id, job, queue_key, force=True)
                if job.run_store is not None:
                    job.run_store.append_event(job_id, RunEvent(
                        "run.in_progress", RunStatus.RUNNING, job.stage, job.progress, job.detail
                    ))
            result = generate(report, job.cancel_event.is_set, register_cancel_handler)
            if job.cancel_event.is_set():
                raise ChatJobCancelled()
            with job.lock:
                job.stage = "已完成"
                job.progress = 100
                job.detail = "回答與交付物已完成"
                job.events.append({
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "stage": job.stage,
                    "progress": 100,
                    "detail": job.detail,
                    "kind": "success",
                })
                workflow = {"stage": job.stage, "progress": 100, "events": list(job.events)}
            result.setdefault("workflow", workflow)
            _finalize_job(
                job_id, job, result,
                status="complete",
                event_type="run.completed",
                run_status=RunStatus.COMPLETED,
            )
        except ChatJobCancelled:
            with job.lock:
                partial_text = job.partial_text.strip()
                job.stage = "已停止"
                job.detail = "使用者已中斷目前工作流"
                job.events.append({
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "stage": job.stage,
                    "progress": job.progress,
                    "detail": job.detail,
                    "kind": "warning",
                })
                workflow = {"stage": job.stage, "progress": job.progress, "events": list(job.events)}
            result = {
                "role": "assistant",
                "content": (partial_text + "\n\n（已停止生成）") if partial_text else "（已停止生成）",
                "stopped": True,
                "workflow": workflow,
            }
            try:
                _finalize_job(
                    job_id, job, result,
                    status="cancelled",
                    event_type="run.cancelled",
                    run_status=RunStatus.CANCELLED,
                )
            except ChatJobLeaseLost as exc:
                with job.lock:
                    job.error = str(exc)
                    job.status = "failed"
                    job.terminal_monotonic = time.monotonic()
                    job.approval_request = None
                    job.approval_expires_at = None
                with _jobs_lock:
                    if _jobs.get(job_id) is job:
                        _jobs.pop(job_id, None)
            except Exception as exc:
                with job.lock:
                    job.error = str(exc)
                    job.callback_state = "failed"
                    job.status = "failed"
                    job.terminal_monotonic = time.monotonic()
                    job.approval_request = None
                    job.approval_expires_at = None
                    _persist_job(job_id, job, queue_key, force=True)
        except ChatJobLeaseLost as exc:
            # A newer recovery epoch owns the durable row. Never let this stale
            # worker resurrect or append to that job.
            with job.lock:
                job.error = str(exc)
                job.stage = "工作租約已失效"
                job.detail = "任務已由新的恢復程序接管"
                job.callback_state = "failed"
                job.terminal_status = "failed"
                job.status = "failed"
                job.terminal_monotonic = time.monotonic()
                job.approval_request = None
                job.approval_expires_at = None
            # The durable row now belongs to a newer epoch.  Removing the
            # stale in-memory facade makes UI/readers immediately reload the
            # authoritative recovered snapshot and enables run reconciliation.
            with _jobs_lock:
                if _jobs.get(job_id) is job:
                    _jobs.pop(job_id, None)
        except Exception as exc:
            with job.lock:
                job.error = str(exc)
                job.stage = "執行失敗"
                job.detail = str(exc)
                job.events.append({
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "stage": job.stage,
                    "progress": job.progress,
                    "detail": job.detail,
                    "kind": "error",
                })
                job.callback_state = "failed"
                job.terminal_status = "failed"
                job.status = "failed"
                job.terminal_monotonic = time.monotonic()
                job.approval_request = None
                job.approval_expires_at = None
                authoritative = True
                try:
                    _persist_job(job_id, job, queue_key, force=True)
                except (ChatJobLeaseLost, OSError, sqlite3.Error):
                    authoritative = False
                if authoritative and job.run_store is not None:
                    try:
                        job.run_store.append_item(job_id, ResponseItem(
                            ItemType.ERROR,
                            {"type": type(exc).__name__, "message": str(exc)},
                        ))
                        job.run_store.append_event(job_id, RunEvent(
                            "run.failed", RunStatus.FAILED, job.stage, job.progress, job.detail
                        ))
                    except Exception:
                        pass
            if not authoritative:
                with _jobs_lock:
                    if _jobs.get(job_id) is job:
                        _jobs.pop(job_id, None)

    try:
        job.future = _job_executor.submit(run)
        job.future.add_done_callback(
            lambda future: _handle_job_future_done(job_id, job, future)
        )
    except queue.Full:
        with job.lock:
            job.status = "failed"
            job.stage = "背景工作佇列已滿"
            job.detail = "目前等待任務已達上限，請取消不需要的任務後重試"
            job.error = job.detail
            job.callback_state = "failed"
            job.terminal_status = "failed"
            job.terminal_monotonic = time.monotonic()
            _persist_job(job_id, job, queue_key, force=True)
        if job.run_store is not None:
            job.run_store.append_event(job_id, RunEvent(
                "run.failed", RunStatus.FAILED, job.stage, job.progress, job.detail
            ))
    return job


def get_chat_job(
    job_id: str | None, *, approval_owner: str | None = None
) -> dict[str, Any] | None:
    if not job_id:
        return None
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return _load_persisted_job(job_id)
    with job.lock:
        supplied_owner_hash = _approval_owner_digest(approval_owner)
        approval_is_local = bool(job.approval_request) and (
            job.approval_owner_hash is not None
            and supplied_owner_hash is not None
            and hmac.compare_digest(job.approval_owner_hash, supplied_owner_hash)
        )
        visible_approval = (
            dict(job.approval_request)
            if approval_is_local and job.approval_request
            else dict(job.approval_record) if job.approval_record else None
        )
        return {
            "status": job.status,
            "partial_text": job.partial_text,
            "result": job.result,
            "error": job.error,
            "stage": job.stage,
            "progress": job.progress,
            "detail": job.detail,
            "events": list(job.events),
            "live_output": job.live_output,
            "approval_request": visible_approval,
            "approval_local": approval_is_local,
            "callback_state": job.callback_state,
        }


def get_agent_run(job_id: str | None) -> dict[str, Any] | None:
    """Return the durable typed run ledger for diagnostics and UI recovery."""
    if not job_id or _run_store is None:
        return None
    run = _run_store.get_run(job_id)
    if run is None:
        return None
    with _jobs_lock:
        live_job = _jobs.get(job_id)
    # A live owner publishes its ledger event immediately after committing the
    # authoritative jobs row.  Reconciliation is only for persisted/orphaned
    # jobs; otherwise a reader could race that tiny finalization window.
    snapshot = None if live_job is not None else get_chat_job(job_id)
    expected = _protocol_status(str(snapshot.get("status"))) if snapshot else None
    if expected in {RunStatus.COMPLETED, RunStatus.CANCELLED, RunStatus.FAILED} and run.status != expected:
        _run_store.append_event(job_id, RunEvent(
            "run.reconciled",
            expected,
            str(snapshot.get("stage") or "狀態已同步"),
            int(snapshot.get("progress") or 0),
            "已依權威工作紀錄修復 run ledger 終態",
        ))
        run = _run_store.get_run(job_id)
        if run is None:
            return None
    return {
        "id": run.id,
        "conversation_id": run.conversation_id,
        "status": run.status,
        "model": run.model,
        "provider": run.provider,
        "metadata": run.metadata,
        "created_at": run.created_at,
        "updated_at": run.updated_at,
        "items": run.items,
        "events": run.events,
    }


def emit_progress(
    reporter: Callable,
    stage: str,
    progress: int,
    detail: str,
    *,
    kind: str = "info",
) -> None:
    """Send structured progress while remaining compatible with simple test reporters."""
    try:
        reporter("", stage=stage, progress=progress, detail=detail, kind=kind)
    except TypeError:
        reporter(f"\n{stage}：{detail}\n")


def forget_chat_job(job_id: str | None) -> None:
    if not job_id:
        return
    with _jobs_lock:
        _jobs.pop(job_id, None)


def cancel_chat_job(job_id: str | None) -> bool:
    """Request cancellation and close the active response stream when possible."""
    if not job_id:
        return False
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return False
    queued_result = None
    handler = None
    with job.lock:
        if job.status not in {"queued", "running", "awaiting_approval", "cancelling"}:
            return False
        future_cancelled = bool(job.status == "queued" and job.future and job.future.cancel())
        if future_cancelled:
            job.cancel_event.set()
            job.stage = "已取消排隊"
            job.detail = "任務尚未執行，已立即從背景工作佇列取消"
            workflow = {"stage": job.stage, "progress": job.progress, "events": list(job.events)}
            queued_result = {"role": "assistant", "content": "（已取消排隊）", "stopped": True, "workflow": workflow}
        else:
            if job.status == "awaiting_approval" and job.approval_decision is None:
                job.approval_decision = False
            job.status = "cancelling"
            job.cancel_event.set()
            handler = job.cancel_handler
            job.approval_event.set()
    # Terminate the live stream/process first.  Durable progress and audit are
    # important, but an unavailable SQLite file must never prevent the actual
    # cancellation handler from stopping external side effects.
    if handler:
        try:
            handler()
        except Exception:
            pass
        handler = None
    if queued_result is None:
        with job.lock:
            if job.status == "cancelling":
                authoritative = True
                try:
                    _persist_job(job_id, job, job.queue_key, force=True)
                except (ChatJobLeaseLost, OSError, sqlite3.Error):
                    authoritative = False
                if authoritative and job.run_store is not None:
                    try:
                        job.run_store.append_event(job_id, RunEvent(
                            "run.cancelling", RunStatus.CANCELLING,
                            job.stage, job.progress, job.detail,
                        ))
                    except Exception:
                        pass
    if queued_result is not None:
        try:
            _finalize_job(
                job_id, job, queued_result,
                status="cancelled",
                event_type="run.cancelled",
                run_status=RunStatus.CANCELLED,
            )
            return True
        except Exception as exc:
            with job.lock:
                job.error = str(exc)
                job.status = "failed"
                job.callback_state = "failed"
                job.terminal_status = "failed"
                job.terminal_monotonic = time.monotonic()
                _persist_job(job_id, job, job.queue_key, force=True)
            if job.run_store is not None:
                job.run_store.append_event(job_id, RunEvent(
                    "run.failed", RunStatus.FAILED, "執行失敗", job.progress, str(exc)
                ))
            return False
    return True


def wait_for_job_approval(
    job_id: str,
    request: dict[str, Any],
    *,
    approval_owner: str | None = None,
) -> bool:
    """Pause one background job until the user approves or rejects an action."""
    if not approval_owner:
        raise PermissionError("高風險操作核准缺少工作階段擁有者，已依安全原則拒絕")
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise RuntimeError("找不到需要核准的背景任務")
    with job.lock:
        job.approval_request = dict(request)
        job.approval_record = _durable_approval_request(request)
        job.approval_owner_hash = _approval_owner_digest(approval_owner)
        job.approval_decision = None
        job.approval_expires_at = time.time() + _APPROVAL_TTL_SECONDS
        job.approval_event.clear()
        job.status = "awaiting_approval"
        job.stage = "等待操作核准"
        job.detail = str(request.get("summary") or request.get("action") or "請確認本機操作")
        _persist_job(job_id, job, job.queue_key, force=True)
        if job.run_store is not None:
            # Persist only the redacted audit arguments.  The full preview is
            # intentionally memory-only and is shown to the approving user.
            job.run_store.append_item(job_id, ResponseItem(
                ItemType.APPROVAL_REQUEST,
                {key: value for key, value in request.items() if key not in {"arguments", "preview"}},
                metadata={"arguments": request.get("arguments", {})},
            ))
            job.run_store.append_event(job_id, RunEvent(
                "run.awaiting_approval", RunStatus.AWAITING_APPROVAL,
                job.stage, job.progress, job.detail,
            ))
    approval_expired = False
    while not job.approval_event.wait(0.25):
        if job.cancel_event.is_set():
            raise ChatJobCancelled()
        if job.approval_expires_at and time.time() >= job.approval_expires_at:
            with job.lock:
                if job.approval_decision is None:
                    job.approval_decision = False
                    approval_expired = True
                    job.approval_event.set()
                    _persist_job(job_id, job, job.queue_key, force=True)
    with job.lock:
        if job.cancel_event.is_set():
            raise ChatJobCancelled()
        approved = bool(job.approval_decision)
        job.approval_request = None
        job.approval_expires_at = None
        job.status = "running"
        job.stage = "已處理操作核准"
        job.detail = (
            "使用者已允許操作" if approved
            else "操作核准已逾時，依安全原則拒絕" if approval_expired
            else "使用者已拒絕操作"
        )
        _persist_job(job_id, job, job.queue_key, force=True)
        return approved


def resolve_job_approval(
    job_id: str | None,
    approved: bool,
    *,
    approval_owner: str | None = None,
) -> bool:
    if not job_id:
        return False
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return False
    with job.lock:
        supplied_owner_hash = _approval_owner_digest(approval_owner)
        owner_matches = (
            job.approval_owner_hash is not None
            and supplied_owner_hash is not None
            and hmac.compare_digest(job.approval_owner_hash, supplied_owner_hash)
        )
        now = time.time()
        if (
            job.status != "awaiting_approval"
            or not job.approval_request
            or job.approval_decision is not None
            or not owner_matches
            or (job.approval_expires_at is not None and now >= job.approval_expires_at)
        ):
            if (
                job.status == "awaiting_approval"
                and job.approval_decision is None
                and job.approval_expires_at is not None
                and now >= job.approval_expires_at
            ):
                job.approval_decision = False
                try:
                    _persist_job(job_id, job, job.queue_key, force=True)
                except (ChatJobLeaseLost, OSError, sqlite3.Error):
                    pass
                finally:
                    # Expiry is fail-closed even if the audit database is
                    # unavailable; never strand the waiter with a decided but
                    # unsignalled approval.
                    job.approval_event.set()
            return False
        job.approval_decision = bool(approved)
        try:
            _persist_job(job_id, job, job.queue_key, force=True)
        except (ChatJobLeaseLost, OSError, sqlite3.Error):
            # A decision that was not durably committed must never authorize a
            # side effect.  Wake the waiter with a fail-closed rejection so a
            # transient SQLite error cannot leave it leased forever.
            job.approval_decision = False
            job.approval_event.set()
            return False
        job.approval_event.set()
    return True
