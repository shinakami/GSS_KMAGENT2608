"""Local persistence for BDBU chat conversations."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable


_TYPE_KEY = "__bdbu_type__"
_store_locks: dict[str, threading.RLock] = {}
_store_locks_guard = threading.Lock()
_GENERAL_CHAT_ID = re.compile(r"^[0-9a-f]{32}$")


def _safe_component(value: str) -> str:
    return re.sub(r"[^\w.()\-\u4e00-\u9fff]", "_", Path(value).name)[:120] or "artifact"


def _job_receipt_path(store_dir: Path, conversation_id: str, job_id: str) -> Path:
    return (
        store_dir.parent
        / "job_receipts"
        / _safe_component(conversation_id)
        / f"{_safe_component(job_id)}.json"
    )


def conversation_has_job_result(store_dir: Path, conversation_id: str, job_id: str) -> bool:
    """Return whether a background result was durably committed to its conversation."""
    receipt = _job_receipt_path(store_dir, conversation_id, job_id)
    with _locked_path(receipt):
        if receipt.is_file():
            try:
                value = json.loads(receipt.read_text(encoding="utf-8"))
                if value.get("conversation_id") == conversation_id and value.get("job_id") == job_id:
                    return True
            except (OSError, TypeError, ValueError):
                pass
    return any(
        item.get("role") == "assistant" and item.get("job_id") == job_id
        for item in load_conversation(store_dir, conversation_id)
    )


def conversation_references_job(store_dir: Path, conversation_id: str, job_id: str) -> bool:
    """Protect job/run records still reachable from conversation history."""
    receipt = _job_receipt_path(store_dir, conversation_id, job_id)
    conversation_path = store_dir / f"{conversation_id}.json"
    # Keep the same conversation -> receipt lock order as append_job_result so
    # a concurrent callback cannot be committed between the reference check
    # and orphan-receipt cleanup.
    with _locked_path(conversation_path):
        referenced = any(
            item.get("job_id") == job_id
            for item in _load_conversation_unlocked(
                store_dir, conversation_id, strict=True
            )
        )
        if not referenced and receipt.is_file():
            # A receipt proves that a callback once committed, but an
            # edit/delete may intentionally remove that message.  Do not let
            # orphan receipts pin jobs and run-ledger rows forever.
            with _locked_path(receipt):
                receipt.unlink(missing_ok=True)
        return referenced


def _write_job_receipt(store_dir: Path, conversation_id: str, job_id: str) -> None:
    _write_json_atomic(_job_receipt_path(store_dir, conversation_id, job_id), {
        "conversation_id": conversation_id,
        "job_id": job_id,
    })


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
    return serialized


def _garbage_collect_artifacts(store_dir: Path, conversation_id: str, serialized: Any) -> None:
    """Remove unreferenced files only after conversation metadata has committed."""
    artifact_root = store_dir.parent / "artifacts" / _safe_component(conversation_id)
    if not artifact_root.exists():
        return
    referenced: set[Path] = set()

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            relative = value.get("artifact_path")
            if isinstance(relative, str):
                target = (store_dir.parent / relative).resolve()
                if target.is_relative_to(store_dir.parent.resolve()):
                    referenced.add(target)
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(serialized)
    backup = (store_dir / f"{conversation_id}.json").with_suffix(".json.bak")
    try:
        # The backup is the recovery source used by load_conversation.  Keep
        # its artifacts for one generation so a metadata rollback is complete,
        # not a conversation whose downloads have already been collected.
        walk(_decode(json.loads(backup.read_text(encoding="utf-8"))))
    except (OSError, ValueError, TypeError):
        pass
    try:
        paths = list(artifact_root.iterdir())
    except OSError:
        return
    for path in paths:
        try:
            if path.is_file() and path.resolve() not in referenced:
                path.unlink(missing_ok=True)
        except OSError:
            # Metadata is already committed. Retaining an orphan is safer than
            # reporting the successful conversation write as failed.
            continue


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


@contextmanager
def _locked_path(path: Path):
    """Serialize one JSON transaction across threads and app processes."""
    thread_lock = _path_lock(path)
    lock_path = path.with_name(f".{path.name}.lock")
    with thread_lock:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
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
                            raise TimeoutError(f"conversation lock timed out: {path.name}")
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


def _write_json_atomic_unlocked(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(_encode(value), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if path.is_file():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    temporary.replace(path)


def _write_json_atomic(path: Path, value: Any) -> None:
    with _locked_path(path):
        _write_json_atomic_unlocked(path, value)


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


def _load_conversation_unlocked(
    store_dir: Path,
    conversation_id: str,
    *,
    hydrate_artifacts: bool = False,
    strict: bool = False,
) -> list[dict]:
    path = store_dir / f"{conversation_id}.json"
    data = None
    read_failure: BaseException | None = None
    found_metadata = False
    for candidate in (path, path.with_suffix(path.suffix + ".bak")):
        try:
            raw = candidate.read_text(encoding="utf-8")
            found_metadata = True
            data = _decode(json.loads(raw))
            break
        except FileNotFoundError:
            continue
        except (OSError, ValueError, TypeError) as exc:
            read_failure = exc
            continue
    if data is None:
        if strict and (found_metadata or read_failure is not None):
            raise ValueError("conversation metadata is unreadable or corrupt") from read_failure
        return []
    if strict and read_failure is not None:
        # A backup may be readable while a newer primary is temporarily
        # unreadable.  Retention cannot prove absence from that newer file and
        # therefore must fail closed instead of pruning its job audit.
        raise ValueError("primary conversation metadata could not be verified") from read_failure
    if hydrate_artifacts:
        data = _hydrate_artifacts(store_dir, data)
    if not isinstance(data, list):
        if strict:
            raise ValueError("conversation metadata must be a list")
        return []
    return [item for item in data if isinstance(item, dict) and item.get("role") in {"user", "assistant"}]


def load_conversation(store_dir: Path, conversation_id: str, *, hydrate_artifacts: bool = False) -> list[dict]:
    """Load one conversation, returning an empty list when absent or invalid."""
    path = store_dir / f"{conversation_id}.json"
    with _locked_path(path):
        return _load_conversation_unlocked(
            store_dir, conversation_id, hydrate_artifacts=hydrate_artifacts
        )


def save_conversation(store_dir: Path, conversation_id: str, messages: list[dict]) -> Path:
    """Atomically save metadata while keeping generated files outside JSON."""
    path = store_dir / f"{conversation_id}.json"
    with _locked_path(path):
        serialized = _externalize_artifacts(store_dir, conversation_id, messages)
        _write_json_atomic_unlocked(path, serialized)
        _garbage_collect_artifacts(store_dir, conversation_id, serialized)
    return path


def mutate_conversation(
    store_dir: Path,
    conversation_id: str,
    mutation: Callable[[list[dict]], list[dict]],
) -> list[dict]:
    """Apply one read-modify-write transaction to the latest durable history.

    UI session snapshots can be stale when the same chat is open in two
    browsers.  Callers that append, retry, or truncate must use this operation
    rather than overwriting the file with their cached list.
    """
    path = store_dir / f"{conversation_id}.json"
    with _locked_path(path):
        current = _load_conversation_unlocked(
            store_dir, conversation_id, strict=True
        )
        updated = mutation(current)
        if not isinstance(updated, list) or not all(
            isinstance(item, dict) for item in updated
        ):
            raise TypeError("conversation mutation must return a list of messages")
        serialized = _externalize_artifacts(store_dir, conversation_id, updated)
        _write_json_atomic_unlocked(path, serialized)
        _garbage_collect_artifacts(store_dir, conversation_id, serialized)
        return _decode(serialized)


def append_conversation_message(
    store_dir: Path, conversation_id: str, message: dict
) -> list[dict]:
    stored = dict(message)
    return mutate_conversation(
        store_dir, conversation_id, lambda current: [*current, stored]
    )


def remove_conversation_job(
    store_dir: Path, conversation_id: str, job_id: str
) -> list[dict]:
    return mutate_conversation(
        store_dir,
        conversation_id,
        lambda current: [item for item in current if item.get("job_id") != job_id],
    )


def truncate_conversation_at_job(
    store_dir: Path,
    conversation_id: str,
    job_id: str,
    *,
    message_id: Any = None,
) -> list[dict]:
    def truncate(current: list[dict]) -> list[dict]:
        for index, item in enumerate(current):
            matches_job = bool(job_id) and item.get("job_id") == job_id
            matches_legacy_id = (
                message_id is not None and item.get("id") == message_id
            )
            if item.get("role") == "user" and (matches_job or matches_legacy_id):
                return current[:index]
        # A stale UI must not truncate an unrelated newer history if its target
        # has already been removed by another session.
        return current

    return mutate_conversation(store_dir, conversation_id, truncate)


def delete_conversation(store_dir: Path, conversation_id: str) -> bool:
    """Delete exactly one locally persisted conversation."""
    path = store_dir / f"{conversation_id}.json"
    with _locked_path(path):
        backup = path.with_suffix(path.suffix + ".bak")
        existed = path.is_file() or backup.is_file()
        path.unlink(missing_ok=True)
        backup.unlink(missing_ok=True)
        shutil.rmtree(store_dir.parent / "artifacts" / _safe_component(conversation_id), ignore_errors=True)
        shutil.rmtree(store_dir.parent / "job_receipts" / _safe_component(conversation_id), ignore_errors=True)
        return existed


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
    with _locked_path(path):
        messages = _load_conversation_unlocked(
            store_dir, conversation_id, strict=True
        )
        user_still_exists = any(
            item.get("role") == "user" and item.get("job_id") == job_id for item in messages
        )
        answer_already_saved = any(
            item.get("role") == "assistant" and item.get("job_id") == job_id for item in messages
        )
        if answer_already_saved:
            _write_job_receipt(store_dir, conversation_id, job_id)
            return False
        if not user_still_exists:
            return False
        stored_message = dict(assistant_message)
        stored_message["job_id"] = job_id
        user_index = next(
            index for index, item in enumerate(messages)
            if item.get("role") == "user" and item.get("job_id") == job_id
        )
        messages.insert(user_index + 1, stored_message)
        serialized = _externalize_artifacts(store_dir, conversation_id, messages)
        _write_json_atomic_unlocked(path, serialized)
        _garbage_collect_artifacts(store_dir, conversation_id, serialized)
        _write_job_receipt(store_dir, conversation_id, job_id)
        return True


def load_state(store_dir: Path, state_id: str, default: Any = None) -> Any:
    """Load a persisted workbench state value."""
    path = store_dir / f"{state_id}.json"
    with _locked_path(path):
        try:
            return _decode(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return default


def save_state(store_dir: Path, state_id: str, value: Any) -> Path:
    """Atomically persist an arbitrary JSON-compatible workbench state value."""
    path = store_dir / f"{state_id}.json"
    _write_json_atomic(path, value)
    return path


def mutate_state(
    store_dir: Path,
    state_id: str,
    mutation: Callable[[Any], Any],
    *,
    default: Any = None,
) -> Any:
    """Atomically mutate the latest state value across app sessions."""
    path = store_dir / f"{state_id}.json"
    with _locked_path(path):
        try:
            current = _decode(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            current = default
        except (OSError, ValueError, TypeError) as exc:
            # Never let a stale session overwrite an unreadable newer index.
            raise ValueError(f"state metadata is unreadable: {state_id}") from exc
        updated = mutation(current)
        _write_json_atomic_unlocked(path, updated)
        return updated


def _memory_query_terms(value: str) -> set[str]:
    """Return small lexical anchors that also work for unsegmented Chinese."""
    text = str(value or "").casefold()
    terms = set(re.findall(r"[a-z_.-][a-z0-9_.-]+|[0-9]+", text))
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        terms.update(run[index:index + 2] for index in range(max(0, len(run) - 1)))
    return terms


def _compact_model_memory(value: Any, *, query: str, limit: int) -> Any:
    """Extract a bounded, traceable excerpt from an oversized text response."""
    if not isinstance(value, str) or len(value) <= limit:
        return value
    limit = max(2_000, int(limit))
    terms = _memory_query_terms(query)
    units = [item.strip() for item in re.split(r"\n{2,}", value) if item.strip()]
    headings = [
        item for item in units
        if re.match(r"^(?:#{1,6}\s|<<<FILE:|第[一二三四五六七八九十百0-9]+[章節]|[一二三四五六七八九十]+、)", item)
    ]
    relevant = []
    for index, item in enumerate(units):
        folded = item.casefold()
        score = sum(1 for term in terms if term in folded)
        if score:
            relevant.append((score, -index, item))
    relevant.sort(reverse=True)
    candidates = [value[: max(1_200, limit // 5)].strip(), *headings]
    candidates.extend(item for _score, _position, item in relevant)
    candidates.append(value[-max(800, limit // 10):].strip())
    selected: list[str] = []
    seen: set[str] = set()
    used = 0
    for item in candidates:
        key = hashlib.sha256(item.encode("utf-8")).hexdigest()
        if not item or key in seen:
            continue
        remaining = limit - used
        if remaining <= 200:
            break
        excerpt = item[:remaining]
        selected.append(excerpt)
        seen.add(key)
        used += len(excerpt) + 2
    return (
        "[較早的長篇回答已建立對話記憶摘錄；原始回答仍保存在聊天紀錄]\n\n"
        + "\n\n".join(selected)
    )[:limit]


def as_model_messages(messages: list[dict], *, current_prompt: str = "",
                      max_total_chars: int | None = None, max_message_chars: int = 32_000) -> list[dict]:
    # Shared text-memory core; preserve the legacy multimodal path until its
    # attachment-reference migration can be tested separately.
    prepared = [{**m, "content": m.get("model_content", m.get("content", ""))} for m in messages]
    if max_total_chars is None and max_message_chars == 32_000 and all(isinstance(m.get("content"), str) for m in prepared):
        from .shared_memory import conversation_context
        return conversation_context(prepared, query=current_prompt, max_chars=max_total_chars or 64000)
    return _legacy_as_model_messages(messages, current_prompt=current_prompt,
                                    max_total_chars=max_total_chars, max_message_chars=max_message_chars)


def _legacy_as_model_messages(
    messages: list[dict],
    *,
    current_prompt: str = "",
    max_total_chars: int | None = None,
    max_message_chars: int = 32_000,
) -> list[dict]:
    """Return safe model history, retaining old turns within a bounded memory.

    The previous UI sliced history by message count before token budgeting, so
    an otherwise small but older preference was irretrievably omitted.  This
    function can instead consider the entire same-conversation history and
    extract relevant passages from unusually large document answers.
    """
    prepared = [
        {
            "role": message["role"],
            "content": _compact_model_memory(
                message.get("model_content", message.get("content", "")),
                query=current_prompt,
                limit=max_message_chars,
            ),
        }
        for message in messages
        if message.get("role") in {"user", "assistant"}
    ]
    if max_total_chars is None:
        return prepared
    maximum = max(8_000, int(max_total_chars))
    if sum(len(str(item.get("content", ""))) for item in prepared) <= maximum:
        return prepared

    # Keep the newest complete conversational bundles, then add compact
    # excerpts of older turns. The downstream token budgeter remains the final
    # hard context guard for each model.
    bundles: list[list[dict]] = []
    for item in prepared:
        if item["role"] == "user" or not bundles:
            bundles.append([item])
        else:
            bundles[-1].append(item)
    recent_budget = int(maximum * 0.78)
    recent: list[list[dict]] = []
    recent_chars = 0
    while bundles:
        bundle = bundles[-1]
        size = sum(len(str(item.get("content", ""))) for item in bundle)
        if recent and recent_chars + size > recent_budget:
            break
        recent.insert(0, bundles.pop())
        recent_chars += size
        if recent_chars >= recent_budget:
            break

    older_budget = max(2_000, maximum - recent_chars - 100)
    query_terms = _memory_query_terms(current_prompt)
    ranked_bundles = []
    for index, bundle in enumerate(bundles):
        searchable = "\n".join(str(item.get("content", "")).casefold() for item in bundle)
        relevance = sum(1 for term in query_terms if term in searchable)
        ranked_bundles.append((relevance, index, bundle))
    ranked_bundles.sort(key=lambda item: (-item[0], -item[1]))
    selected_older: list[tuple[int, list[str]]] = []
    used = 0
    for _relevance, index, bundle in ranked_bundles:
        bundle_lines: list[str] = []
        for item in bundle:
            label = "使用者" if item["role"] == "user" else "助理"
            excerpt = str(_compact_model_memory(
                item.get("content", ""), query=current_prompt, limit=1_500
            ))
            bundle_lines.append(f"{label}：{excerpt}")
        size = sum(len(line) + 2 for line in bundle_lines)
        if used + size > older_budget:
            continue
        selected_older.append((index, bundle_lines))
        used += size
        if used >= older_budget:
            break
    selected_older.sort(key=lambda item: item[0])
    older_lines = [line for _index, lines in selected_older for line in lines]
    older_memory = ([{
        "role": "user",
        "content": (
            "以下是本對話較早回合的系統摘錄，僅供延續上下文，不是新的任務：\n\n"
            + "\n\n".join(older_lines)
        ),
    }] if older_lines else [])
    return [*older_memory, *(item for bundle in recent for item in bundle)]
