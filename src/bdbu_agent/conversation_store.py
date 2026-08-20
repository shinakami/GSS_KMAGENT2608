"""Local persistence for BDBU chat conversations."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any


_TYPE_KEY = "__bdbu_type__"
_store_locks: dict[str, threading.RLock] = {}
_store_locks_guard = threading.Lock()
_GENERAL_CHAT_ID = re.compile(r"^[0-9a-f]{32}$")


def _safe_component(value: str) -> str:
    return re.sub(r"[^\w.()\-\u4e00-\u9fff]", "_", Path(value).name)[:120] or "artifact"


def _externalize_artifacts(store_dir: Path, conversation_id: str, messages: list[dict]) -> list[dict]:
    artifact_root = store_dir.parent / "artifacts" / _safe_component(conversation_id)
    referenced: set[Path] = set()

    def walk(value: Any) -> Any:
        if isinstance(value, dict):
            data = value.get("data")
            copied = {
                key: walk(item)
                for key, item in value.items()
                if not (key == "data" and isinstance(data, bytes))
            }
            if isinstance(data, bytes):
                digest = hashlib.sha256(data).hexdigest()
                filename = _safe_component(str(value.get("name", "artifact.bin")))
                artifact_root.mkdir(parents=True, exist_ok=True)
                target = artifact_root / f"{digest[:16]}_{filename}"
                if not target.exists():
                    temporary = target.with_suffix(target.suffix + ".tmp")
                    temporary.write_bytes(data)
                    temporary.replace(target)
                relative = target.relative_to(store_dir.parent)
                copied.update({"artifact_path": relative.as_posix(), "sha256": digest, "size": len(data)})
                referenced.add(target.resolve())
            elif isinstance(value.get("artifact_path"), str):
                copied["artifact_path"] = value["artifact_path"]
                target = (store_dir.parent / value["artifact_path"]).resolve()
                if target.is_relative_to(store_dir.parent.resolve()):
                    referenced.add(target)
            return copied
        if isinstance(value, list):
            return [walk(item) for item in value]
        return value

    serialized = walk(messages)
    if artifact_root.exists():
        for path in artifact_root.iterdir():
            if path.is_file() and path.resolve() not in referenced:
                path.unlink()
    return serialized


def _hydrate_artifacts(store_dir: Path, value: Any) -> Any:
    if isinstance(value, dict):
        hydrated = {key: _hydrate_artifacts(store_dir, item) for key, item in value.items()}
        relative = value.get("artifact_path")
        if isinstance(relative, str):
            target = (store_dir.parent / relative).resolve()
            if target.is_relative_to(store_dir.parent.resolve()) and target.is_file():
                hydrated["data"] = target.read_bytes()
        return hydrated
    if isinstance(value, list):
        return [_hydrate_artifacts(store_dir, item) for item in value]
    return value


def _path_lock(path: Path) -> threading.RLock:
    lock_key = str(path.resolve())
    with _store_locks_guard:
        return _store_locks.setdefault(lock_key, threading.RLock())


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = _path_lock(path)
    with lock:
        temporary = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        temporary.write_text(json.dumps(_encode(value), ensure_ascii=False, indent=2), encoding="utf-8")
        if path.is_file():
            shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
        temporary.replace(path)


def _encode(value: Any) -> Any:
    if isinstance(value, bytes):
        return {_TYPE_KEY: "bytes", "data": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get(_TYPE_KEY) == "bytes" and isinstance(value.get("data"), str):
            return base64.b64decode(value["data"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def load_artifact_bytes(store_dir: Path, artifact: dict) -> bytes:
    """Read one persisted artifact only when the caller explicitly requests it."""
    if isinstance(artifact.get("data"), bytes):
        return artifact["data"]
    relative = artifact.get("artifact_path")
    if not isinstance(relative, str):
        raise FileNotFoundError("artifact has no persisted path")
    root = store_dir.parent.resolve()
    target = (store_dir.parent / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError("artifact path is unavailable")
    data = target.read_bytes()
    expected = artifact.get("sha256")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("artifact checksum mismatch")
    return data


def load_conversation(store_dir: Path, conversation_id: str, *, hydrate_artifacts: bool = False) -> list[dict]:
    """Load one conversation, returning an empty list when absent or invalid."""
    path = store_dir / f"{conversation_id}.json"
    with _path_lock(path):
        data = None
        for candidate in (path, path.with_suffix(path.suffix + ".bak")):
            try:
                data = _decode(json.loads(candidate.read_text(encoding="utf-8")))
                break
            except (OSError, ValueError, TypeError):
                continue
        if data is None:
            return []
        if hydrate_artifacts:
            data = _hydrate_artifacts(store_dir, data)
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and item.get("role") in {"user", "assistant"}]


def save_conversation(store_dir: Path, conversation_id: str, messages: list[dict]) -> Path:
    """Atomically save metadata while keeping generated files outside JSON."""
    path = store_dir / f"{conversation_id}.json"
    with _path_lock(path):
        serialized = _externalize_artifacts(store_dir, conversation_id, messages)
        _write_json_atomic(path, serialized)
    return path


def delete_conversation(store_dir: Path, conversation_id: str) -> bool:
    """Delete exactly one locally persisted conversation."""
    path = store_dir / f"{conversation_id}.json"
    with _path_lock(path):
        try:
            path.unlink()
            path.with_suffix(path.suffix + ".bak").unlink(missing_ok=True)
            shutil.rmtree(store_dir.parent / "artifacts" / _safe_component(conversation_id), ignore_errors=True)
            return True
        except FileNotFoundError:
            return False


def normalize_general_chat_index(value: Any) -> list[dict]:
    """Return safe, unique general-chat index entries from persisted state."""
    if not isinstance(value, list):
        return []
    normalized = []
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        conversation_id = item.get("id")
        if not isinstance(conversation_id, str) or not _GENERAL_CHAT_ID.fullmatch(conversation_id):
            continue
        if conversation_id in seen:
            continue
        title = item.get("title")
        if not isinstance(title, str) or not title.strip():
            title = "新對話"
        entry = {"id": conversation_id, "title": title.strip()[:80]}
        if isinstance(item.get("updated_at"), str):
            entry["updated_at"] = item["updated_at"]
        normalized.append(entry)
        seen.add(conversation_id)
    return normalized


def append_job_result(
    store_dir: Path, conversation_id: str, job_id: str, assistant_message: dict
) -> bool:
    """Append a background answer only while its originating user message still exists."""
    path = store_dir / f"{conversation_id}.json"
    with _path_lock(path):
        messages = load_conversation(store_dir, conversation_id)
        user_still_exists = any(
            item.get("role") == "user" and item.get("job_id") == job_id for item in messages
        )
        answer_already_saved = any(
            item.get("role") == "assistant" and item.get("job_id") == job_id for item in messages
        )
        if not user_still_exists or answer_already_saved:
            return False
        assistant_message["job_id"] = job_id
        messages.append(assistant_message)
        _write_json_atomic(path, _externalize_artifacts(store_dir, conversation_id, messages))
        return True


def load_state(store_dir: Path, state_id: str, default: Any = None) -> Any:
    """Load a persisted workbench state value."""
    path = store_dir / f"{state_id}.json"
    try:
        return _decode(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return default


def save_state(store_dir: Path, state_id: str, value: Any) -> Path:
    """Atomically persist an arbitrary JSON-compatible workbench state value."""
    path = store_dir / f"{state_id}.json"
    _write_json_atomic(path, value)
    return path


def as_model_messages(messages: list[dict]) -> list[dict]:
    """Return only API-supported conversation fields from stored UI messages."""
    return [
        {"role": message["role"], "content": message.get("model_content", message.get("content", ""))}
        for message in messages
        if message.get("role") in {"user", "assistant"}
    ]
