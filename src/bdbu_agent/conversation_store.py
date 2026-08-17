"""Local persistence for BDBU chat conversations."""

from __future__ import annotations

import base64
import json
import threading
from pathlib import Path
from typing import Any


_TYPE_KEY = "__bdbu_type__"
_store_locks: dict[str, threading.RLock] = {}
_store_locks_guard = threading.Lock()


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


def load_conversation(store_dir: Path, conversation_id: str) -> list[dict]:
    """Load one conversation, returning an empty list when absent or invalid."""
    path = store_dir / f"{conversation_id}.json"
    with _path_lock(path):
        try:
            data = _decode(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return []
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict) and item.get("role") in {"user", "assistant"}]


def save_conversation(store_dir: Path, conversation_id: str, messages: list[dict]) -> Path:
    """Atomically save a conversation, including generated artifact bytes."""
    path = store_dir / f"{conversation_id}.json"
    _write_json_atomic(path, messages)
    return path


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
        _write_json_atomic(path, messages)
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
