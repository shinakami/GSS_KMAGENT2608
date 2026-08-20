"""Normalize user input without flattening file identity or purpose."""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Any, Iterable

from .response_protocol import ItemType, ResponseItem


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff"}
TEMPLATE_EXTENSIONS = {".docx", ".pptx", ".xlsx", ".pdf"}
ATTACHMENT_ROLE_LABELS = {
    "輸出範本": "template",
    "參考資料": "reference",
    "待轉換來源": "source",
    "template": "template",
    "reference": "reference",
    "source": "source",
}


def resolve_attachment_role(
    name: str,
    *,
    selected: str = "自動判斷",
    task_type: str = "",
    prompt: str = "",
) -> str:
    """Resolve an explicit attachment role before any document routing."""
    if selected in ATTACHMENT_ROLE_LABELS:
        return ATTACHMENT_ROLE_LABELS[selected]
    lowered_name = name.casefold()
    lowered_prompt = prompt.casefold()
    template_words = ("範本", "模板", "template", "格式相同", "排版相同", "依照附件", "套用")
    # Strong wording can reveal template intent even when the task router calls
    # the request a generic knowledge-document job (including common typos such
    # as 「上船」for「上傳」).  A mere reference to an attachment is
    # intentionally insufficient, so source documents do not become templates.
    strong_template_intent = bool(
        re.search(
            r"(?:寫入|套用|依照|依據|使用).{0,24}"
            r"(?:上傳|上船|附件|範本|模板|規格書).{0,24}"
            r"(?:輸出|產出|生成|建立|pdf|word|文件)",
            lowered_prompt,
        )
        or re.search(
            r"(?:上傳|上船|附件|範本|模板|規格書).{0,24}"
            r"(?:格式|排版|套用|寫入).{0,24}(?:輸出|產出|生成|pdf|word|文件)",
            lowered_prompt,
        )
    )
    if Path(name).suffix.lower() == ".docx" and (
        any(word in lowered_name for word in ("範本", "模板", "template"))
        or strong_template_intent
        or (
            task_type == "template_document"
            and any(word in lowered_prompt for word in template_words)
        )
    ):
        return "template"
    return "reference"


def infer_attachment_role(name: str, *, task_type: str = "", requested_role: str = "") -> str:
    if requested_role:
        return requested_role
    lowered = name.casefold()
    if task_type == "template_document" or any(word in lowered for word in ("範本", "模板", "template")):
        return "template"
    return "reference"


def normalize_input_items(
    prompt: str,
    attachments: Iterable[dict[str, Any]] = (),
    *,
    task_type: str = "",
    constraints: dict[str, Any] | None = None,
) -> list[ResponseItem]:
    """Create persistence-safe input records; raw file bytes are never embedded."""
    items = [ResponseItem(ItemType.INPUT_TEXT, prompt, role="user")]
    for attachment in attachments:
        name = Path(str(attachment.get("name") or "attachment")).name
        suffix = Path(name).suffix.lower()
        role = infer_attachment_role(
            name,
            task_type=task_type,
            requested_role=str(attachment.get("role") or ""),
        )
        item_type = ItemType.INPUT_IMAGE if suffix in IMAGE_EXTENSIONS else ItemType.INPUT_FILE
        if role == "template" and suffix in TEMPLATE_EXTENSIONS:
            item_type = ItemType.TEMPLATE_FILE
        metadata = {
            "name": name,
            "mime": attachment.get("mime") or mimetypes.guess_type(name)[0] or "application/octet-stream",
            "suffix": suffix,
            "attachment_role": role,
        }
        for key in ("path", "size", "sha256", "source", "structure_id"):
            if attachment.get(key) is not None:
                metadata[key] = attachment[key]
        items.append(ResponseItem(item_type, None, role="user", metadata=metadata))
    if constraints:
        items.append(ResponseItem(ItemType.USER_CONSTRAINT, constraints, role="user"))
    return items
