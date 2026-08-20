"""Fail-closed input checks shared by chat, knowledge production and custom agents."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image


MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_EDGE = 2048
MAX_CONTEXT_TOKENS = 60_000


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


def image_data_url(name: str, data: bytes) -> tuple[str, dict]:
    prepared, mime, audit = prepare_model_image(name, data)
    return f"data:{mime};base64,{base64.b64encode(prepared).decode('ascii')}", audit
