"""Cross-process Office capacity and bounded child-process lifecycle helpers."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from typing import Iterable


_THREAD_LOCK = threading.RLock()
_ACTIVE_PROCESSES: set[subprocess.Popen] = set()
_ACTIVE_LOCK = threading.Lock()


class OfficeWorkerTimeout(TimeoutError):
    pass


@dataclass(frozen=True, slots=True)
class OfficeProcessResult:
    returncode: int
    stdout: str
    stderr: str


def _lock_file(stream) -> bool:
    if os.name == "nt":
        import msvcrt

        try:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock_file(stream) -> None:
    if os.name == "nt":
        import msvcrt

        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl

    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def office_capacity(timeout: float = 300.0):
    """Allow only one Word/LibreOffice conversion per user machine."""
    lock_path = Path(tempfile.gettempdir()) / "bdbu-agent-office-render.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with _THREAD_LOCK, lock_path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        while not _lock_file(stream):
            if time.monotonic() - started >= max(1.0, timeout):
                raise OfficeWorkerTimeout("Office render queue wait timed out")
            time.sleep(0.1)
        try:
            yield {"queue_wait_seconds": round(time.monotonic() - started, 3)}
        finally:
            _unlock_file(stream)


def _terminate_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True,
            timeout=20,
            check=False,
        )
    else:
        try:
            os.killpg(process.pid, 15)
        except (OSError, ProcessLookupError):
            process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _cleanup_active_processes() -> None:
    with _ACTIVE_LOCK:
        processes = list(_ACTIVE_PROCESSES)
    for process in processes:
        try:
            _terminate_tree(process)
        except Exception:
            pass


atexit.register(_cleanup_active_processes)


def run_office_process(
    command: Iterable[str],
    *,
    timeout: float,
    cwd: Path | None = None,
    environment: dict[str, str] | None = None,
) -> OfficeProcessResult:
    """Run one conversion process and always reclaim its process tree."""
    creationflags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    )
    process = subprocess.Popen(
        list(command),
        cwd=str(cwd) if cwd else None,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=creationflags,
        start_new_session=os.name != "nt",
    )
    with _ACTIVE_LOCK:
        _ACTIVE_PROCESSES.add(process)
    try:
        try:
            stdout, stderr = process.communicate(timeout=max(1.0, float(timeout)))
        except subprocess.TimeoutExpired as exc:
            _terminate_tree(process)
            stdout, stderr = process.communicate()
            raise OfficeWorkerTimeout(
                f"Office process exceeded {timeout:g} seconds"
            ) from exc
        return OfficeProcessResult(process.returncode, stdout or "", stderr or "")
    finally:
        if process.poll() is None:
            _terminate_tree(process)
        with _ACTIVE_LOCK:
            _ACTIVE_PROCESSES.discard(process)
