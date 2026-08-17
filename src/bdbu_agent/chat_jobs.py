"""Background jobs that survive Streamlit page reruns and workspace switches."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable


class ChatJobCancelled(Exception):
    """Raised when a user intentionally stops a generation."""


@dataclass
class ChatJob:
    status: str = "running"
    partial_text: str = ""
    result: dict | None = None
    error: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    cancel_handler: Callable[[], None] | None = field(default=None, repr=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


_jobs: dict[str, ChatJob] = {}
_jobs_lock = threading.Lock()


def start_chat_job(
    job_id: str,
    generate: Callable[[Callable[[str], None], Callable[[], bool], Callable[[Callable[[], None]], None]], dict],
    on_complete: Callable[[dict], None],
) -> ChatJob:
    job = ChatJob()
    with _jobs_lock:
        _jobs[job_id] = job

    def report(text: str) -> None:
        with job.lock:
            job.partial_text += text

    def register_cancel_handler(handler: Callable[[], None]) -> None:
        call_now = False
        with job.lock:
            job.cancel_handler = handler
            call_now = job.cancel_event.is_set()
        if call_now:
            handler()

    def run() -> None:
        try:
            result = generate(report, job.cancel_event.is_set, register_cancel_handler)
            on_complete(result)
            with job.lock:
                job.result = result
                job.status = "complete"
        except ChatJobCancelled:
            with job.lock:
                partial_text = job.partial_text.strip()
            result = {
                "role": "assistant",
                "content": (partial_text + "\n\n（已停止生成）") if partial_text else "（已停止生成）",
                "stopped": True,
            }
            try:
                on_complete(result)
                with job.lock:
                    job.result = result
                    job.status = "cancelled"
            except Exception as exc:
                with job.lock:
                    job.error = str(exc)
                    job.status = "failed"
        except Exception as exc:
            with job.lock:
                job.error = str(exc)
                job.status = "failed"

    threading.Thread(target=run, name=f"bdbu-chat-{job_id[:8]}", daemon=True).start()
    return job


def get_chat_job(job_id: str | None) -> dict[str, Any] | None:
    if not job_id:
        return None
    with _jobs_lock:
        job = _jobs.get(job_id)
    if job is None:
        return None
    with job.lock:
        return {
            "status": job.status,
            "partial_text": job.partial_text,
            "result": job.result,
            "error": job.error,
        }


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
    with job.lock:
        if job.status not in {"running", "cancelling"}:
            return False
        job.status = "cancelling"
        job.cancel_event.set()
        handler = job.cancel_handler
    if handler:
        try:
            handler()
        except Exception:
            pass
    return True
