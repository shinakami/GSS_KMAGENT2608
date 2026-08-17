import os
import subprocess
from pathlib import Path


TEXT_EXTENSIONS = {".py", ".txt", ".md", ".json", ".csv", ".html", ".css", ".js", ".toml", ".yaml", ".yml"}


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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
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
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def run_python(root: Path, code: str, timeout: int = 60) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    script = root / "_agent_run.py"
    script.write_text(code, encoding="utf-8")
    try:
        completed = subprocess.run(
            [str(Path(__import__("sys").executable)), str(script)], cwd=root,
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        return {"exit_code": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr}
    except subprocess.TimeoutExpired as exc:
        return {"exit_code": -1, "stdout": exc.stdout or "", "stderr": f"執行超過 {timeout} 秒，已停止。"}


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
