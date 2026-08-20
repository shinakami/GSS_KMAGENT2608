import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


TEXT_EXTENSIONS = {".py", ".txt", ".md", ".json", ".csv", ".html", ".css", ".js", ".toml", ".yaml", ".yml"}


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


def _versioned_output_target(target: Path, data: bytes) -> Path:
    if not target.exists() or target.read_bytes() == data:
        return target
    for version in range(2, 10_000):
        candidate = target.with_name(f"{target.stem}_v{version}{target.suffix}")
        if not candidate.exists() or candidate.read_bytes() == data:
            return candidate
    raise RuntimeError("輸出檔案版本數已超過安全上限")


def resolve_inside(root: Path, relative: str) -> Path:
    root = root.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise ValueError("路徑超出 Agent 工作區")
    return target


def list_workspace(root: Path, max_files: int = 2000) -> list[dict]:
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for path in root.rglob("*"):
        try:
            if path.is_file():
                files.append({"name": str(path.relative_to(root)), "size": path.stat().st_size, "is_text": path.suffix.lower() in TEXT_EXTENSIONS})
                if len(files) >= max_files:
                    break
        except (OSError, PermissionError):
            continue
    return sorted(files, key=lambda item: item["name"].lower())


def save_bytes(root: Path, relative: str, data: bytes) -> Path:
    target = resolve_inside(root, relative)
    if Path(relative).parts and Path(relative).parts[0].casefold() == "outputs":
        target = _versioned_output_target(target, data)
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
    _atomic_write(target, content.encode("utf-8"))
    return target


def run_python(root: Path, code: str, timeout: int = 60) -> dict:
    """Execute generated code through stdin without persisting a source file.

    The process receives the durable workspace path through BDBU_WORKSPACE but
    starts in a disposable working directory.  Code that intentionally creates
    a deliverable must write it to that explicit workspace path.
    """
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    environment = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "BDBU_WORKSPACE": str(root),
    }
    try:
        with tempfile.TemporaryDirectory(prefix="bdbu-agent-") as temporary:
            completed = subprocess.run(
                [sys.executable, "-I", "-"],
                input=code,
                cwd=temporary,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=environment,
            )
            return {
                "exit_code": completed.returncode,
                "stdout": completed.stdout,
                "stderr": completed.stderr,
                "execution_mode": "ephemeral_stdin",
                "source_persisted": False,
            }
    except subprocess.TimeoutExpired as exc:
        return {
            "exit_code": -1,
            "stdout": exc.stdout or "",
            "stderr": f"執行超過 {timeout} 秒，已停止。",
            "execution_mode": "ephemeral_stdin",
            "source_persisted": False,
        }


def run_powershell(root: Path, command: str, timeout: int = 60) -> dict:
    root = root.resolve()
    if not root.is_dir():
        raise ValueError("工作目錄不存在")
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
            cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env={**os.environ, "PYTHONUTF8": "1"},
        )
        return {"exit_code": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"exit_code": -1, "stdout": exc.stdout or "", "stderr": f"執行超過 {timeout} 秒，已停止。"}
