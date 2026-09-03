import os
import hashlib
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit, urlunsplit


TEXT_EXTENSIONS = {".py", ".txt", ".md", ".json", ".csv", ".html", ".css", ".js", ".toml", ".yaml", ".yml"}

_SUBPROCESS_ENV_ALLOWLIST = {
    "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "COMSPEC",
    "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "HOME", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
    "PROGRAMFILES(X86)", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE",
}
_output_locks: dict[str, threading.RLock] = {}
_output_locks_guard = threading.Lock()


def _without_windows_extended_prefix(value: str) -> str:
    """Normalize ordinary and extended Windows paths to one lock key."""
    if os.name != "nt":
        return value
    if value.startswith("\\\\?\\UNC\\"):
        return "\\\\" + value[8:]
    if value.startswith("\\\\?\\"):
        return value[4:]
    return value


def _without_proxy_userinfo(value: str) -> str:
    """Remove proxy URL credentials before exposing an environment to tools."""
    if "@" not in value:
        return value
    has_scheme = "://" in value
    parsed = urlsplit(value if has_scheme else f"//{value}")
    if not parsed.hostname:
        return ""
    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host
    if parsed.port is not None:
        netloc += f":{parsed.port}"
    scrubbed = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    return scrubbed if has_scheme else scrubbed.removeprefix("//")


def safe_subprocess_environment(*, workspace: Path | None = None) -> dict[str, str]:
    """Build an allowlisted child environment without model/API credentials."""
    extra_names = {
        item.strip().upper()
        for item in os.getenv("BDBU_TOOL_ENV_ALLOWLIST", "").split(",")
        if item.strip()
    }
    allowed = _SUBPROCESS_ENV_ALLOWLIST | extra_names
    sensitive_suffixes = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIAL")
    environment = {
        key: value for key, value in os.environ.items()
        if key.upper() in allowed and not key.upper().endswith(sensitive_suffixes)
    }
    for key in list(environment):
        if key.upper() in {"HTTP_PROXY", "HTTPS_PROXY"}:
            environment[key] = _without_proxy_userinfo(environment[key])
    environment.update({"PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    if workspace is not None:
        environment["BDBU_WORKSPACE"] = str(workspace.resolve())
    return environment


def _atomic_write(target: Path, data: bytes) -> None:
    """Replace one file atomically, leaving no shared-name temporary file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _locked_output_target(target: Path):
    """Reserve one logical output name across threads and app processes."""
    resolved = Path(_without_windows_extended_prefix(os.path.abspath(str(target))))
    # Windows may report different path casing before and after a parent/file
    # is created. A normalized key is required for a real same-name lock.
    key = os.path.normcase(str(resolved))
    with _output_locks_guard:
        thread_lock = _output_locks.setdefault(key, threading.RLock())
    with thread_lock:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]
        lock_path = resolved.parent / f".bdbu-output-{digest}.lock"
        with lock_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                deadline = time.monotonic() + 30.0
                while True:
                    try:
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"output reservation timed out: {resolved.name}")
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:  # pragma: no cover - exercised on macOS/Linux deployments.
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _versioned_output_target(target: Path, data: bytes) -> Path:
    if not target.exists() or target.read_bytes() == data:
        return target
    for version in range(2, 10_000):
        candidate = target.with_name(f"{target.stem}_v{version}{target.suffix}")
        if not candidate.exists() or candidate.read_bytes() == data:
            return candidate
    raise RuntimeError("輸出檔案版本數已超過安全上限")


def resolve_inside(root: Path, relative: str) -> Path:
    root = Path(_without_windows_extended_prefix(
        os.path.realpath(os.path.abspath(str(root)))
    ))
    target = Path(_without_windows_extended_prefix(
        os.path.realpath(os.path.abspath(str(root / relative)))
    ))
    normalized_root = os.path.normcase(str(root))
    normalized_target = os.path.normcase(str(target))
    try:
        contained = os.path.commonpath([normalized_root, normalized_target]) == normalized_root
    except ValueError:
        contained = False
    if not contained:
        raise ValueError("路徑超出 Agent 工作區")
    return target


def list_workspace(root: Path, max_files: int = 2000) -> list[dict]:
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for path in root.rglob("*"):
        try:
            if path.is_file():
                if path.name.startswith(".bdbu-output-") and path.suffix == ".lock":
                    continue
                files.append({"name": str(path.relative_to(root)), "size": path.stat().st_size, "is_text": path.suffix.lower() in TEXT_EXTENSIONS})
                if len(files) >= max_files:
                    break
        except (OSError, PermissionError):
            continue
    return sorted(files, key=lambda item: item["name"].lower())


def save_bytes(root: Path, relative: str, data: bytes) -> Path:
    target = resolve_inside(root, relative)
    with _locked_output_target(target):
        if Path(relative).parts and Path(relative).parts[0].casefold() == "outputs":
            while True:
                candidate = _versioned_output_target(target, data)
                if candidate == target:
                    _atomic_write(candidate, data)
                    return candidate
                # The logical base-name lock serializes normal version
                # selection.  Also reserve the selected physical name because
                # another process may explicitly request report_v2.* while we
                # are saving report.*.
                with _locked_output_target(candidate):
                    if _versioned_output_target(target, data) != candidate:
                        continue
                    _atomic_write(candidate, data)
                    return candidate
        _atomic_write(target, data)
        return target


def read_text(root: Path, relative: str) -> str:
    target = resolve_inside(root, relative)
    if target.suffix.lower() not in TEXT_EXTENSIONS:
        raise ValueError("此格式不支援文字編輯")
    return target.read_text(encoding="utf-8", errors="replace")


def save_text(root: Path, relative: str, content: str) -> Path:
    target = resolve_inside(root, relative)
    if target.suffix.lower() not in TEXT_EXTENSIONS:
        raise ValueError("請使用文字或程式檔副檔名")
    with _locked_output_target(target):
        if Path(relative).parts and Path(relative).parts[0].casefold() == "outputs":
            data = content.encode("utf-8")
            while True:
                candidate = _versioned_output_target(target, data)
                if candidate == target:
                    _atomic_write(candidate, data)
                    return candidate
                with _locked_output_target(candidate):
                    if _versioned_output_target(target, data) != candidate:
                        continue
                    _atomic_write(candidate, data)
                    return candidate
        _atomic_write(target, content.encode("utf-8"))
        return target


def save_text_path(
    target: Path, content: str, *, versioned: bool = False
) -> Path:
    """Write an already-canonical, explicitly authorized absolute path."""
    # Do not resolve again here: the authorization layer binds and rechecks
    # the canonical target before calling us. Re-resolving a mutable junction
    # would reintroduce the approval/use TOCTOU this API is meant to close.
    target = Path(_without_windows_extended_prefix(os.path.abspath(str(target))))
    if target.suffix.lower() not in TEXT_EXTENSIONS:
        raise ValueError("請使用文字或程式檔副檔名")
    data = content.encode("utf-8")
    with _locked_output_target(target):
        if versioned:
            while True:
                candidate = _versioned_output_target(target, data)
                if candidate == target:
                    _atomic_write(candidate, data)
                    return candidate
                with _locked_output_target(candidate):
                    if _versioned_output_target(target, data) != candidate:
                        continue
                    _atomic_write(candidate, data)
                    return candidate
        _atomic_write(target, data)
        return target


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            completed = subprocess.run(
                ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                env=safe_subprocess_environment(),
            )
            if completed.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass


def _run_cancellable_process(
    arguments: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    timeout: int,
    input_text: str | None = None,
    register_cancel_handler: Callable[[Callable[[], None]], None] | None = None,
) -> tuple[int, str, str, bool, bool]:
    cancel_requested = threading.Event()
    creationflags = (
        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
    )
    process = subprocess.Popen(
        arguments,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=environment,
        creationflags=creationflags,
        start_new_session=os.name != "nt",
    )

    def cancel() -> None:
        cancel_requested.set()
        _terminate_process_tree(process)

    if register_cancel_handler is not None:
        register_cancel_handler(cancel)
    timed_out = False
    try:
        stdout, stderr = process.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(process)
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            # A failed Windows tree kill can leave a descendant holding the
            # inherited pipe handles.  Never let timeout/cancel turn into an
            # unbounded wait; kill the direct child and stop draining pipes.
            try:
                process.kill()
            except OSError:
                pass
            for stream in (process.stdout, process.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            stdout, stderr = "", "process tree did not terminate cleanly"
    return process.returncode, stdout or "", stderr or "", timed_out, cancel_requested.is_set()


def run_python(
    root: Path,
    code: str,
    timeout: int = 60,
    *,
    register_cancel_handler: Callable[[Callable[[], None]], None] | None = None,
) -> dict:
    """Execute generated code through stdin without persisting a source file.

    The process receives the durable workspace path through BDBU_WORKSPACE but
    starts in a disposable working directory.  Code that intentionally creates
    a deliverable must write it to that explicit workspace path.
    """
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    environment = safe_subprocess_environment(workspace=root)
    with tempfile.TemporaryDirectory(prefix="bdbu-agent-") as temporary:
        exit_code, stdout, stderr, timed_out, was_cancelled = _run_cancellable_process(
            [sys.executable, "-I", "-"],
            cwd=temporary,
            timeout=timeout,
            environment=environment,
            input_text=code,
            register_cancel_handler=register_cancel_handler,
        )
        return {
            "exit_code": -2 if was_cancelled else (-1 if timed_out else exit_code),
            "stdout": stdout,
            "stderr": (
                "使用者已停止執行。" if was_cancelled
                else f"執行超過 {timeout} 秒，已停止。" if timed_out
                else stderr
            ),
            "execution_mode": "ephemeral_stdin",
            "source_persisted": False,
            "sandbox_strength": "process_isolation_only",
            "cancel_supported": True,
        }


def run_powershell(
    root: Path,
    command: str,
    timeout: int = 60,
    *,
    register_cancel_handler: Callable[[Callable[[], None]], None] | None = None,
) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("工作目錄不存在")
    exit_code, stdout, stderr, timed_out, was_cancelled = _run_cancellable_process(
        ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=root,
        timeout=timeout,
        environment=safe_subprocess_environment(workspace=root),
        register_cancel_handler=register_cancel_handler,
    )
    return {
        "exit_code": -2 if was_cancelled else (-1 if timed_out else exit_code),
        "stdout": stdout,
        "stderr": (
            "使用者已停止執行。" if was_cancelled
            else f"執行超過 {timeout} 秒，已停止。" if timed_out
            else stderr
        ),
        "cancel_supported": True,
        "sandbox_strength": "current_user_permissions",
    }
