"""Fail-closed input checks shared by chat, knowledge production and custom agents."""

from __future__ import annotations

import base64
import copy
import re
from io import BytesIO
from pathlib import Path

from PIL import Image


MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_EDGE = 2048
MAX_CONTEXT_TOKENS = 60_000
SAFE_INPUT_TOKENS = 52_000


def validate_file_payload(name: str, data: bytes) -> None:
    if not data:
        raise ValueError(f"附件 {Path(name).name} 是空檔案")
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(
            f"附件 {Path(name).name} 為 {len(data) / 1024 / 1024:.1f} MB，"
            f"超過單檔 {MAX_FILE_BYTES / 1024 / 1024:.0f} MB 安全上限"
        )


def prepare_model_image(name: str, data: bytes) -> tuple[bytes, str, dict]:
    validate_file_payload(name, data)
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            width, height = image.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"圖片 {Path(name).name} 有 {width * height:,} 像素，超過 {MAX_IMAGE_PIXELS:,} 像素安全上限"
                )
            converted = image.convert("RGB")
            converted.thumbnail((MAX_IMAGE_EDGE, MAX_IMAGE_EDGE), Image.Resampling.LANCZOS)
            output = BytesIO()
            converted.save(output, format="JPEG", quality=88, optimize=True)
            prepared = output.getvalue()
            return prepared, "image/jpeg", {
                "original_size": [width, height],
                "model_size": list(converted.size),
                "original_bytes": len(data),
                "model_bytes": len(prepared),
            }
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"圖片 {Path(name).name} 無法解碼：{exc}") from exc


def _estimate_value_tokens(value) -> int:
    if isinstance(value, str):
        if value.startswith("data:") and ";base64," in value:
            encoded = value.split(",", 1)[1]
            return max(1, len(encoded) // 4)
        cjk = sum(1 for char in value if "\u3400" <= char <= "\u9fff")
        return cjk + max(0, len(value) - cjk) // 4 + 1
    if isinstance(value, dict):
        return sum(_estimate_value_tokens(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_estimate_value_tokens(item) for item in value)
    return 1


def validate_model_context(messages, max_tokens: int = MAX_CONTEXT_TOKENS) -> int:
    estimated = _estimate_value_tokens(messages)
    if estimated > max_tokens:
        raise ValueError(
            f"輸入內容預估 {estimated:,} tokens，超過目前模型安全輸入上限 {max_tokens:,}；"
            "請減少附件、縮短對話，或將大型文件加入知識庫後再查詢。"
        )
    return estimated


def _trim_tagged_payload(text: str, tag: str, max_chars: int) -> tuple[str, int]:
    pattern = re.compile(rf"(<{tag}>\s*)(.*?)(\s*</{tag}>)", re.DOTALL | re.IGNORECASE)
    removed = 0

    def replace(match: re.Match) -> str:
        nonlocal removed
        body = match.group(2)
        if len(body) <= max_chars:
            return match.group(0)
        head = max_chars * 2 // 3
        tail = max_chars - head
        removed += len(body) - max_chars
        compacted = body[:head] + "\n…（中間內容已由 Context Budgeter 壓縮）…\n" + body[-tail:]
        return match.group(1) + compacted + match.group(3)

    return pattern.sub(replace, text), removed


def fit_model_context(messages, max_tokens: int = SAFE_INPUT_TOKENS) -> tuple[list, dict]:
    """Fit messages into a safe input budget while preserving active contracts.

    System messages and the newest user request are retained. Old conversational
    turns are dropped first; large evidence containers are then compacted. Data
    URLs are never truncated because doing so would corrupt an image payload.
    """
    prepared = copy.deepcopy(list(messages or []))
    original_tokens = _estimate_value_tokens(prepared)
    audit = {
        "status": "unchanged",
        "original_estimated_tokens": original_tokens,
        "final_estimated_tokens": original_tokens,
        "dropped_history_messages": 0,
        "trimmed_characters": 0,
        "max_input_tokens": max_tokens,
    }
    if original_tokens <= max_tokens:
        return prepared, audit

    # Preserve every system contract plus the two most recent non-system turns.
    non_system = [index for index, item in enumerate(prepared) if item.get("role") != "system"]
    protected = set(non_system[-2:])
    index = 0
    while _estimate_value_tokens(prepared) > max_tokens and index < len(prepared):
        item = prepared[index]
        if item.get("role") != "system" and index not in protected:
            prepared.pop(index)
            protected = {value - 1 if value > index else value for value in protected}
            audit["dropped_history_messages"] += 1
            continue
        index += 1

    tag_limits = {
        "knowledge_base": 24_000,
        "chapter_knowledge": 18_000,
        "task_attachments": 18_000,
        "web_sources": 18_000,
        "powershell_result": 8_000,
    }
    for item in prepared:
        content = item.get("content")
        containers = [content] if isinstance(content, str) else (
            [part for part in content if isinstance(part, dict) and part.get("type") == "text"]
            if isinstance(content, list) else []
        )
        for container in containers:
            text = container if isinstance(container, str) else str(container.get("text", ""))
            for tag, limit in tag_limits.items():
                text, removed = _trim_tagged_payload(text, tag, limit)
                audit["trimmed_characters"] += removed
            if isinstance(container, dict):
                container["text"] = text
            else:
                item["content"] = text

    # Last resort for unusually large untagged prose. Keep both the instruction
    # prefix and recent suffix instead of sending a multi-million-token request.
    for item in prepared:
        if _estimate_value_tokens(prepared) <= max_tokens:
            break
        content = item.get("content")
        if not isinstance(content, str) or content.startswith("data:") or len(content) <= 20_000:
            continue
        keep = 20_000
        compacted = content[: keep * 2 // 3] + "\n…（內容已壓縮）…\n" + content[-keep // 3 :]
        audit["trimmed_characters"] += len(content) - len(compacted)
        item["content"] = compacted

    while _estimate_value_tokens(prepared) > max_tokens:
        candidates = [
            item for item in prepared
            if isinstance(item.get("content"), str)
            and not item["content"].startswith("data:")
            and len(item["content"]) > 4_000
        ]
        if not candidates:
            break
        item = max(candidates, key=lambda value: len(value["content"]))
        content = item["content"]
        current_tokens = _estimate_value_tokens(prepared)
        target_length = max(4_000, int(len(content) * max_tokens / max(1, current_tokens) * 0.85))
        if target_length >= len(content):
            target_length = max(4_000, len(content) // 2)
        compacted = (
            content[: target_length * 2 // 3]
            + "\n…（內容已依模型 Context 預算壓縮）…\n"
            + content[-target_length // 3 :]
        )
        audit["trimmed_characters"] += len(content) - len(compacted)
        item["content"] = compacted

    final_tokens = _estimate_value_tokens(prepared)
    audit["final_estimated_tokens"] = final_tokens
    audit["status"] = "compacted"
    if final_tokens > max_tokens:
        raise ValueError(
            f"輸入內容壓縮後仍預估 {final_tokens:,} tokens，超過安全上限 {max_tokens:,}；"
            "請減少同時上傳的圖片或將大型附件改加入知識庫。"
        )
    return prepared, audit


def image_data_url(name: str, data: bytes) -> tuple[str, dict]:
    prepared, mime, audit = prepare_model_image(name, data)
    return f"data:{mime};base64,{base64.b64encode(prepared).decode('ascii')}", audit
