"""Background jobs that survive Streamlit page reruns and workspace switches."""

from __future__ import annotations

import threading
import json
import sqlite3
import time
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .response_protocol import ItemType, ResponseItem, RunEvent, RunStatus, RunStore


class ChatJobCancelled(Exception):
    """Raised when a user intentionally stops a generation."""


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
    approval_decision: bool | None = field(default=None, repr=False)
    approval_event: threading.Event = field(default_factory=threading.Event, repr=False)
    on_complete: Callable[[dict], None] | None = field(default=None, repr=False)


_jobs: dict[str, ChatJob] = {}
_jobs_lock = threading.Lock()
_store_path: Path | None = None
_run_store: RunStore | None = None


def _protocol_status(status: str) -> str:
    return {
        "complete": RunStatus.COMPLETED,
        "cancelled": RunStatus.CANCELLED,
        "awaiting_approval": RunStatus.AWAITING_APPROVAL,
        "cancelling": RunStatus.CANCELLING,
        "failed": RunStatus.FAILED,
        "running": RunStatus.RUNNING,
    }.get(status, RunStatus.QUEUED)


def configure_job_store(path: Path) -> None:
    """Enable durable job progress and close jobs abandoned by a prior process."""
    global _store_path, _run_store
    resolved = Path(path).resolve()
    if _store_path == resolved:
        return
    _store_path = resolved
    _run_store = RunStore(resolved.with_name("agent_runs.sqlite3"))
    _store_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(_store_path) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, status TEXT NOT NULL, stage TEXT NOT NULL,
                progress INTEGER NOT NULL, detail TEXT NOT NULL, partial_text TEXT NOT NULL,
                live_output TEXT NOT NULL, error TEXT, events_json TEXT NOT NULL,
                queue_key TEXT NOT NULL, updated_at TEXT NOT NULL
            )"""
        )
        connection.execute(
            """UPDATE jobs SET status='failed', stage='可從檢查點續跑',
               detail='應用程式已重新啟動，將從最後一個文件檢查點續跑',
               error='應用程式重新啟動造成任務中斷', updated_at=?
               WHERE status IN ('queued','running','awaiting_approval','cancelling')""",
            (datetime.now().isoformat(timespec="seconds"),),
        )


def _persist_job(job_id: str, job: ChatJob, queue_key: str, *, force: bool = False) -> None:
    if _store_path is None:
        return
    now = time.monotonic()
    if not force and now - job.last_persisted < 0.5:
        return
    job.last_persisted = now
    with sqlite3.connect(_store_path, timeout=10) as connection:
        connection.execute(
            """INSERT INTO jobs(job_id,status,stage,progress,detail,partial_text,live_output,error,
               events_json,queue_key,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(job_id) DO UPDATE SET status=excluded.status,stage=excluded.stage,
               progress=excluded.progress,detail=excluded.detail,partial_text=excluded.partial_text,
               live_output=excluded.live_output,error=excluded.error,events_json=excluded.events_json,
               queue_key=excluded.queue_key,updated_at=excluded.updated_at""",
            (
                job_id, job.status, job.stage, job.progress, job.detail,
                job.partial_text[-100000:], job.live_output, job.error,
                json.dumps(job.events, ensure_ascii=False), queue_key,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )


def _load_persisted_job(job_id: str) -> dict[str, Any] | None:
    if _store_path is None or not _store_path.exists():
        return None
    with sqlite3.connect(_store_path) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute("SELECT * FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    if row is None:
        return None
    try:
        events = json.loads(row["events_json"])
    except (TypeError, ValueError):
        events = []
    return {
        "status": row["status"], "partial_text": row["partial_text"], "result": None,
        "error": row["error"], "stage": row["stage"], "progress": row["progress"],
        "detail": row["detail"], "events": events, "live_output": row["live_output"],
    }


def start_chat_job(
    job_id: str,
    generate: Callable[[Callable[[str], None], Callable[[], bool], Callable[[Callable[[], None]], None]], dict],
    on_complete: Callable[[dict], None],
    *,
    queue_key: str = "default",
    conversation_id: str = "default",
    model: str = "",
    provider: str = "gss",
    input_items: list[ResponseItem | dict[str, Any]] | None = None,
) -> ChatJob:
    job = ChatJob(queue_key=queue_key, on_complete=on_complete)
    with _jobs_lock:
        _jobs[job_id] = job
    _persist_job(job_id, job, queue_key, force=True)
    if _run_store is not None:
        _run_store.create_run(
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
            if text:
                job.partial_text += text
                if kind == "output":
                    job.live_output = (job.live_output + text)[-20000:]
            if stage is not None:
                job.stage = stage
            if progress is not None:
                job.progress = max(job.progress, min(99, max(0, int(progress))))
            if detail is not None:
                job.detail = detail
            if stage is not None or detail is not None:
                event = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "stage": stage or job.stage,
                    "progress": job.progress,
                    "detail": detail or "",
                    "kind": kind,
                }
                if not job.events or any(event.get(key) != job.events[-1].get(key) for key in ("stage", "progress", "detail")):
                    job.events.append(event)
                    job.events = job.events[-120:]
                    if _run_store is not None:
                        _run_store.append_event(job_id, RunEvent(
                            type=f"run.{kind}",
                            status=_protocol_status(job.status),
                            stage=event["stage"],
                            progress=event["progress"],
                            detail=event["detail"],
                        ))
            _persist_job(job_id, job, queue_key)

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
                if _run_store is not None:
                    _run_store.append_event(job_id, RunEvent(
                        "run.in_progress", RunStatus.RUNNING, job.stage, job.progress, job.detail
                    ))
            result = generate(report, job.cancel_event.is_set, register_cancel_handler)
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
            if _run_store is not None:
                _run_store.append_item(job_id, ResponseItem(
                    ItemType.ASSISTANT_MESSAGE,
                    result.get("content", ""),
                    role="assistant",
                ))
                for trace in result.get("tool_trace") or []:
                    call_item = _run_store.append_item(job_id, ResponseItem(
                        ItemType.TOOL_CALL,
                        None,
                        metadata={
                            "name": trace.get("tool"),
                            "arguments": trace.get("arguments", {}),
                        },
                    ))
                    _run_store.append_item(job_id, ResponseItem(
                        ItemType.TOOL_RESULT,
                        trace.get("result") or trace.get("error") or "",
                        metadata={
                            "tool_call_id": call_item.id,
                            "name": trace.get("tool"),
                            "is_error": bool(trace.get("error")),
                        },
                    ))
                for source in result.get("sources") or []:
                    _run_store.append_item(job_id, ResponseItem(
                        ItemType.CITATION,
                        None,
                        metadata={
                            "citation_id": source.get("citation_id"),
                            "title": source.get("title"),
                            "url": source.get("url"),
                        },
                    ))
                if result.get("citation_audit") or result.get("knowledge_audit"):
                    _run_store.append_item(job_id, ResponseItem(
                        ItemType.VALIDATION_RESULT,
                        {
                            "citations": result.get("citation_audit"),
                            "knowledge": result.get("knowledge_audit"),
                        },
                    ))
                for artifact in [result.get("artifact"), *(result.get("artifacts") or [])]:
                    if isinstance(artifact, dict):
                        _run_store.append_item(job_id, ResponseItem(
                            ItemType.ARTIFACT,
                            None,
                            metadata={key: value for key, value in artifact.items() if key != "data"},
                        ))
                _run_store.append_event(job_id, RunEvent(
                    "run.completed", RunStatus.COMPLETED, job.stage, 100, job.detail
                ))
            on_complete(result)
            with job.lock:
                job.result = result
                job.status = "complete"
                _persist_job(job_id, job, queue_key, force=True)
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
            if _run_store is not None:
                _run_store.append_item(job_id, ResponseItem(
                    ItemType.ASSISTANT_MESSAGE, result["content"], role="assistant"
                ))
                _run_store.append_event(job_id, RunEvent(
                    "run.cancelled", RunStatus.CANCELLED, job.stage, job.progress, job.detail
                ))
            try:
                on_complete(result)
                with job.lock:
                    job.result = result
                    job.status = "cancelled"
                    _persist_job(job_id, job, queue_key, force=True)
            except Exception as exc:
                with job.lock:
                    job.error = str(exc)
                    job.status = "failed"
                    _persist_job(job_id, job, queue_key, force=True)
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
                job.status = "failed"
                _persist_job(job_id, job, queue_key, force=True)
                if _run_store is not None:
                    _run_store.append_item(job_id, ResponseItem(
                        ItemType.ERROR,
                        {"type": type(exc).__name__, "message": str(exc)},
                    ))
                    _run_store.append_event(job_id, RunEvent(
                        "run.failed", RunStatus.FAILED, job.stage, job.progress, job.detail
                    ))

    # Workflows run independently. Model calls themselves are serialized by
    # llm_client, so web I/O, approvals and document rendering never occupy the
    # scarce model-service slot.
    threading.Thread(target=run, name=f"bdbu-chat-job-{job_id[:8]}", daemon=True).start()
    return job


def get_chat_job(job_id: str | None) -> dict[str, Any] | None:
    if not job_id:
        return None
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return _load_persisted_job(job_id)
    with job.lock:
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
            "approval_request": dict(job.approval_request) if job.approval_request else None,
        }


def get_agent_run(job_id: str | None) -> dict[str, Any] | None:
    """Return the durable typed run ledger for diagnostics and UI recovery."""
    if not job_id or _run_store is None:
        return None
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
    callback = None
    handler = None
    with job.lock:
        if job.status not in {"queued", "running", "awaiting_approval", "cancelling"}:
            return False
        if job.status == "queued":
            job.cancel_event.set()
            job.status = "cancelled"
            job.stage = "已取消排隊"
            job.detail = "任務尚未執行，已立即從邏輯佇列取消"
            workflow = {"stage": job.stage, "progress": job.progress, "events": list(job.events)}
            queued_result = {"role": "assistant", "content": "（已取消排隊）", "stopped": True, "workflow": workflow}
            job.result = queued_result
            callback = job.on_complete
            _persist_job(job_id, job, job.queue_key, force=True)
            if _run_store is not None:
                _run_store.append_event(job_id, RunEvent(
                    "run.cancelled", RunStatus.CANCELLED, job.stage, job.progress, job.detail
                ))
        else:
            job.status = "cancelling"
            job.cancel_event.set()
            handler = job.cancel_handler
            job.approval_event.set()
            _persist_job(job_id, job, job.queue_key, force=True)
            if _run_store is not None:
                _run_store.append_event(job_id, RunEvent(
                    "run.cancelling", RunStatus.CANCELLING, job.stage, job.progress, job.detail
                ))
    if queued_result is not None:
        if callback:
            try:
                callback(queued_result)
            except Exception as exc:
                with job.lock:
                    job.error = str(exc)
                    job.status = "failed"
                    _persist_job(job_id, job, job.queue_key, force=True)
                return False
        return True
    if handler:
        try:
            handler()
        except Exception:
            pass
    return True


def wait_for_job_approval(job_id: str, request: dict[str, Any]) -> bool:
    """Pause one background job until the user approves or rejects an action."""
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        raise RuntimeError("找不到需要核准的背景任務")
    with job.lock:
        job.approval_request = dict(request)
        job.approval_decision = None
        job.approval_event.clear()
        job.status = "awaiting_approval"
        job.stage = "等待操作核准"
        job.detail = str(request.get("summary") or request.get("action") or "請確認本機操作")
        _persist_job(job_id, job, job.queue_key, force=True)
        if _run_store is not None:
            _run_store.append_item(job_id, ResponseItem(
                ItemType.APPROVAL_REQUEST,
                {key: value for key, value in request.items() if key != "arguments"},
                metadata={"arguments": request.get("arguments", {})},
            ))
            _run_store.append_event(job_id, RunEvent(
                "run.awaiting_approval", RunStatus.AWAITING_APPROVAL,
                job.stage, job.progress, job.detail,
            ))
    while not job.approval_event.wait(0.25):
        if job.cancel_event.is_set():
            raise ChatJobCancelled()
    with job.lock:
        if job.cancel_event.is_set():
            raise ChatJobCancelled()
        approved = bool(job.approval_decision)
        job.approval_request = None
        job.status = "running"
        job.stage = "已處理操作核准"
        job.detail = "使用者已允許操作" if approved else "使用者已拒絕操作"
        _persist_job(job_id, job, job.queue_key, force=True)
        return approved


def resolve_job_approval(job_id: str | None, approved: bool) -> bool:
    if not job_id:
        return False
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return False
    with job.lock:
        if job.status != "awaiting_approval" or not job.approval_request:
            return False
        job.approval_decision = bool(approved)
        job.approval_event.set()
    return True
