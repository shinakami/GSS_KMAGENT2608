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


def _payload_units(body: str) -> list[str]:
    """Split evidence at semantic boundaries, never through a table row or K node."""
    marker = re.compile(
        r"(?=^###\s+(?:\[K[0-9A-F]{12}\]|(?:本機|任務)附件：|\[S\d+\]))",
        re.MULTILINE | re.IGNORECASE,
    )
    units = [item.strip() for item in marker.split(body) if item.strip()]
    if len(units) <= 1:
        units = [item.strip() for item in re.split(r"\n{2,}", body) if item.strip()]
    if len(units) <= 1 and len(body) > 8_000 and "\t" not in body:
        # Plain prose without structural markers may still be enormous. Split
        # at sentence boundaries, falling back to bounded prose windows. This
        # path is never used for system/schema messages.
        sentences = [item for item in re.split(r"(?<=[。！？!?])", body) if item]
        if len(sentences) > 1:
            units, current = [], ""
            for sentence in sentences:
                if current and len(current) + len(sentence) > 4_000:
                    units.append(current.strip())
                    current = ""
                current += sentence
            if current.strip():
                units.append(current.strip())
        else:
            units = [body[start:start + 4_000] for start in range(0, len(body), 4_000)]
    return units


def _trim_tagged_payload(text: str, tag: str, max_chars: int) -> tuple[str, dict]:
    pattern = re.compile(rf"(<{tag}>\s*)(.*?)(\s*</{tag}>)", re.DOTALL | re.IGNORECASE)
    stats = {"removed_characters": 0, "omitted_units": 0, "kept_knowledge_ids": []}

    def replace(match: re.Match) -> str:
        body = match.group(2)
        if len(body) <= max_chars:
            stats["kept_knowledge_ids"].extend(
                "K" + item.upper() for item in re.findall(r"\[K([0-9A-F]{12})\]", body, re.IGNORECASE)
            )
            return match.group(0)
        kept: list[str] = []
        used = 0
        units = _payload_units(body)
        for unit in units:
            projected = used + (2 if kept else 0) + len(unit)
            if projected > max_chars:
                continue
            kept.append(unit)
            used = projected
        if not kept:
            # A single indivisible unit cannot be cut safely. Leave it intact;
            # the caller will fail with an actionable budget error rather than
            # silently corrupting a table, citation or JSON contract.
            return match.group(0)
        omitted = max(0, len(units) - len(kept))
        marker_text = f"\n\n…（Context Budgeter 省略 {omitted} 個完整資料單位）…" if omitted else ""
        compacted = "\n\n".join(kept) + marker_text
        stats["removed_characters"] += max(0, len(body) - len(compacted))
        stats["omitted_units"] += omitted
        stats["kept_knowledge_ids"].extend(
            "K" + item.upper() for item in re.findall(r"\[K([0-9A-F]{12})\]", compacted, re.IGNORECASE)
        )
        return match.group(1) + compacted + match.group(3)

    return pattern.sub(replace, text), stats


def _conversation_bundles(messages: list[dict]) -> list[list[int]]:
    """Group a user turn with every assistant/tool message that belongs to it.

    OpenAI-compatible APIs reject orphaned tool results and assistant tool
    calls.  Context eviction therefore operates on complete conversational
    bundles instead of individual messages.
    """
    bundles: list[list[int]] = []
    current: list[int] = []
    for index, item in enumerate(messages):
        role = str(item.get("role") or "")
        if role == "system":
            continue
        if role == "user":
            if current:
                bundles.append(current)
            current = [index]
        else:
            current.append(index)
    if current:
        bundles.append(current)
    return bundles


def _drop_oldest_bundle(messages: list[dict]) -> int:
    bundles = _conversation_bundles(messages)
    if len(bundles) <= 1:
        return 0
    removed = set(bundles[0])
    messages[:] = [item for index, item in enumerate(messages) if index not in removed]
    return len(removed)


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
        "dropped_history_bundles": 0,
        "trimmed_characters": 0,
        "omitted_evidence_units": 0,
        "kept_evidence_ids": [],
        "max_input_tokens": max_tokens,
    }
    if original_tokens <= max_tokens:
        return prepared, audit

    # Preserve every system contract and the complete bundle containing the
    # latest user task. Drop older turns atomically so tool_call/tool pairs can
    # never become syntactically invalid.
    while _estimate_value_tokens(prepared) > max_tokens:
        removed = _drop_oldest_bundle(prepared)
        if not removed:
            break
        audit["dropped_history_messages"] += removed
        audit["dropped_history_bundles"] += 1

    safe_character_budget = max(8_000, int(max_tokens * 1.8))
    tag_limits = {
        "knowledge_base": min(80_000, int(safe_character_budget * 0.48)),
        "chapter_knowledge": min(70_000, int(safe_character_budget * 0.48)),
        "task_attachments": min(50_000, int(safe_character_budget * 0.34)),
        "web_sources": min(40_000, int(safe_character_budget * 0.28)),
        "powershell_result": min(16_000, int(safe_character_budget * 0.10)),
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
                text, stats = _trim_tagged_payload(text, tag, limit)
                audit["trimmed_characters"] += int(stats["removed_characters"])
                audit["omitted_evidence_units"] += int(stats["omitted_units"])
                audit["kept_evidence_ids"].extend(stats["kept_knowledge_ids"])
            if isinstance(container, dict):
                container["text"] = text
            else:
                item["content"] = text

    final_tokens = _estimate_value_tokens(prepared)
    audit["final_estimated_tokens"] = final_tokens
    audit["kept_evidence_ids"] = list(dict.fromkeys(audit["kept_evidence_ids"]))
    audit["status"] = "compacted"
    if final_tokens > max_tokens:
        raise ValueError(
            f"輸入內容壓縮後仍預估 {final_tokens:,} tokens，超過安全上限 {max_tokens:,}；"
            "目前批次的必要系統契約、章節結構或附件仍過大；請縮小章節批次、"
            "把參考文件加入知識庫，或分開產製多份輸出範本。"
        )
    return prepared, audit


def image_data_url(name: str, data: bytes) -> tuple[str, dict]:
    prepared, mime, audit = prepare_model_image(name, data)
    return f"data:{mime};base64,{base64.b64encode(prepared).decode('ascii')}", audit
