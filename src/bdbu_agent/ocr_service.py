"""Local OCR capability detection and scanned-PDF processing.

The OCR executable is intentionally treated as an optional system dependency.
This module validates the complete runtime contract (renderer, OCR engine and
requested language packs) before a scanned page is admitted to the knowledge
pipeline.
"""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Iterable

from PIL import Image, ImageFilter, ImageOps


DEFAULT_OCR_LANGUAGES = "chi_tra+eng"
DEFAULT_OCR_DPI = 300
DEFAULT_OCR_MAX_PAGES = 100
DEFAULT_OCR_PSM = 6


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


def _enabled(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().casefold() not in {"0", "false", "no", "off"}


def _tool_environment(tessdata_prefix: str = "") -> dict[str, str]:
    """Give local OCR tools only the operating-system environment they need."""
    allowed = {
        "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG",
        "LC_ALL", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    }
    environment = {key: value for key, value in os.environ.items() if key in allowed}
    environment.update({"PYTHONUTF8": "1"})
    if tessdata_prefix:
        environment["TESSDATA_PREFIX"] = tessdata_prefix
    return environment


def _resolve_tool(
    name: str,
    configured: str,
    candidates: Iterable[str],
    path_value: str,
) -> str:
    configured = configured.strip().strip('"')
    if configured:
        expanded = os.path.expandvars(os.path.expanduser(configured))
        if Path(expanded).is_file():
            return str(Path(expanded))
        return shutil.which(expanded, path=path_value) or ""
    discovered = shutil.which(name, path=path_value)
    if discovered:
        return discovered
    return next((item for item in candidates if Path(item).is_file()), "")


def _run_tool(command: list[str], *, tessdata_prefix: str = "", timeout: int = 15):
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=_tool_environment(tessdata_prefix),
    )


def _language_codes(value: str) -> list[str]:
    return list(dict.fromkeys(
        item.strip() for item in re.split(r"[+,;\s]+", value) if item.strip()
    ))


def _status_cache_key() -> tuple[str, ...]:
    return (
        os.getenv("BDBU_TESSERACT_CMD") or os.getenv("TESSERACT_CMD", ""),
        os.getenv("BDBU_PDFTOPPM_CMD") or os.getenv("PDFTOPPM_CMD", ""),
        os.getenv("TESSDATA_PREFIX", ""),
        os.getenv("BDBU_PDF_OCR_LANGUAGES", DEFAULT_OCR_LANGUAGES),
        os.getenv("PATH", ""),
        os.getenv("BDBU_PDF_OCR_DPI", str(DEFAULT_OCR_DPI)),
        os.getenv("BDBU_PDF_OCR_MAX_PAGES", str(DEFAULT_OCR_MAX_PAGES)),
        os.getenv("BDBU_PDF_OCR_PSM", str(DEFAULT_OCR_PSM)),
        os.getenv("BDBU_PDF_OCR_PREPROCESS", "true"),
        os.getenv("BDBU_PDF_OCR_AUTO_ROTATE", "true"),
        os.getenv("BDBU_PDF_OCR_MIN_CHARS", "8"),
    )


@lru_cache(maxsize=16)
def _cached_ocr_status(cache_key: tuple[str, ...]) -> dict:
    configured_tesseract, configured_pdftoppm, tessdata_prefix, language_value, path_value = (
        cache_key[:5]
    )
    tesseract = _resolve_tool("tesseract", configured_tesseract, [
        str(Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe"),
        "C:/Program Files/Tesseract-OCR/tesseract.exe",
        "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
    ], path_value)
    pdftoppm = _resolve_tool("pdftoppm", configured_pdftoppm, [
        str(
            Path.home()
            / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/"
            "poppler/Library/bin/pdftoppm.exe"
        ),
        "/opt/homebrew/bin/pdftoppm",
        "/usr/local/bin/pdftoppm",
    ], path_value)
    required_languages = _language_codes(language_value) or _language_codes(DEFAULT_OCR_LANGUAGES)
    issues: list[dict[str, str]] = []
    version = ""
    installed_languages: list[str] = []

    if not tesseract:
        issues.append({
            "code": "tesseract_missing",
            "message": (
                f"設定的 Tesseract OCR 路徑不存在：{configured_tesseract}"
                if configured_tesseract else "找不到 Tesseract OCR 執行檔"
            ),
        })
    else:
        try:
            completed = _run_tool([tesseract, "--version"], tessdata_prefix=tessdata_prefix)
            version_output = (completed.stdout or completed.stderr).splitlines()
            version = version_output[0].strip() if version_output else ""
            if completed.returncode != 0:
                issues.append({
                    "code": "tesseract_unhealthy",
                    "message": "Tesseract 無法正常執行",
                })
        except (OSError, subprocess.SubprocessError) as exc:
            issues.append({
                "code": "tesseract_unhealthy",
                "message": f"Tesseract 健康檢查失敗：{exc}",
            })
        try:
            completed = _run_tool([tesseract, "--list-langs"], tessdata_prefix=tessdata_prefix)
            if completed.returncode == 0:
                installed_languages = sorted(
                    line.strip() for line in completed.stdout.splitlines()
                    if line.strip() and not line.casefold().startswith("list of available languages")
                )
            else:
                detail = (completed.stderr or completed.stdout).strip()[:240]
                issues.append({
                    "code": "language_list_failed",
                    "message": f"無法讀取 Tesseract 語言包：{detail}",
                })
        except (OSError, subprocess.SubprocessError) as exc:
            issues.append({
                "code": "language_list_failed",
                "message": f"無法讀取 Tesseract 語言包：{exc}",
            })

    if not pdftoppm:
        issues.append({
            "code": "pdftoppm_missing",
            "message": (
                f"設定的 Poppler pdftoppm 路徑不存在：{configured_pdftoppm}"
                if configured_pdftoppm else "找不到 Poppler pdftoppm PDF 渲染工具"
            ),
        })
    missing_languages = [item for item in required_languages if item not in installed_languages]
    if tesseract and missing_languages:
        issues.append({
            "code": "ocr_languages_missing",
            "message": "缺少 OCR 語言包：" + "、".join(missing_languages),
        })
    if tessdata_prefix and not Path(tessdata_prefix).is_dir():
        issues.append({
            "code": "tessdata_prefix_invalid",
            "message": f"TESSDATA_PREFIX 目錄不存在：{tessdata_prefix}",
        })

    blocking_codes = {
        "tesseract_missing", "tesseract_unhealthy", "language_list_failed",
        "pdftoppm_missing", "ocr_languages_missing", "tessdata_prefix_invalid",
    }
    available = not any(item["code"] in blocking_codes for item in issues)
    return {
        "available": available,
        "status": "available" if available else "unavailable",
        "tesseract": {
            "available": bool(tesseract), "path": tesseract, "version": version,
        },
        "pdftoppm": {"available": bool(pdftoppm), "path": pdftoppm},
        "tessdata_prefix": tessdata_prefix,
        "required_languages": required_languages,
        "installed_languages": installed_languages,
        "missing_languages": missing_languages,
        "languages": "+".join(required_languages),
        "dpi": _bounded_int("BDBU_PDF_OCR_DPI", DEFAULT_OCR_DPI, 150, 600),
        "max_pages": _bounded_int(
            "BDBU_PDF_OCR_MAX_PAGES", DEFAULT_OCR_MAX_PAGES, 1, 500
        ),
        "psm": _bounded_int("BDBU_PDF_OCR_PSM", DEFAULT_OCR_PSM, 1, 13),
        "preprocess": _enabled("BDBU_PDF_OCR_PREPROCESS", True),
        "auto_rotate": _enabled("BDBU_PDF_OCR_AUTO_ROTATE", True),
        "issues": issues,
        "message": (
            f"OCR 已就緒（{'+'.join(required_languages)}，"
            f"{_bounded_int('BDBU_PDF_OCR_DPI', DEFAULT_OCR_DPI, 150, 600)} DPI）"
            if available else "；".join(item["message"] for item in issues)
        ),
    }


def pdf_ocr_status(*, refresh: bool = False) -> dict:
    if refresh:
        _cached_ocr_status.cache_clear()
    return deepcopy(_cached_ocr_status(_status_cache_key()))


def clear_pdf_ocr_status_cache() -> None:
    _cached_ocr_status.cache_clear()


def pdf_ocr_available() -> bool:
    return bool(pdf_ocr_status().get("available"))


def assess_ocr_text(text: str) -> dict:
    """Reject empty/garbled OCR before it can become searchable knowledge."""
    value = str(text or "")
    visible = [char for char in value if not char.isspace()]
    meaningful = re.findall(r"[0-9A-Za-z\u3400-\u4dbf\u4e00-\u9fff]", value)
    replacements = value.count("\ufffd") + value.count("\x00")
    visible_count = len(visible)
    meaningful_count = len(meaningful)
    meaningful_ratio = meaningful_count / max(1, visible_count)
    replacement_ratio = replacements / max(1, visible_count)
    minimum_chars = _bounded_int("BDBU_PDF_OCR_MIN_CHARS", 8, 1, 200)

    reasons: list[str] = []
    if meaningful_count < minimum_chars:
        reasons.append(f"可辨識文字少於 {minimum_chars} 字")
    if replacement_ratio > 0.02:
        reasons.append("亂碼或無效字元比例過高")
    if visible_count and meaningful_ratio < 0.35:
        reasons.append("可用文字比例過低")
    failed = bool(reasons)
    warning = not failed and (meaningful_count < 30 or meaningful_ratio < 0.55)
    return {
        "status": "failed" if failed else ("warning" if warning else "pass"),
        "meaningful_characters": meaningful_count,
        "visible_characters": visible_count,
        "meaningful_ratio": round(meaningful_ratio, 4),
        "replacement_ratio": round(replacement_ratio, 4),
        "reasons": reasons,
    }


def _estimate_deskew_angle(image: Image.Image) -> float:
    sample = image.copy()
    sample.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
    inverted = ImageOps.invert(sample.convert("L"))
    ink = inverted.point(lambda value: 255 if value >= 48 else 0)
    histogram = ink.histogram()
    ink_pixels = sum(histogram[1:])
    if ink_pixels < max(100, ink.width * ink.height * 0.001):
        return 0.0
    best_angle = 0.0
    best_score = -1
    for step in range(-6, 7):
        angle = step / 2
        rotated = ink.rotate(angle, expand=True, fillcolor=0)
        projection = rotated.getprojection()[1]
        score = sum(value * value for value in projection)
        if score > best_score:
            best_score = score
            best_angle = angle
    return best_angle if abs(best_angle) >= 0.5 else 0.0


def preprocess_ocr_image(source: Path, target: Path) -> dict:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("L")
        image = ImageOps.autocontrast(image, cutoff=1)
        image = image.filter(ImageFilter.MedianFilter(size=3))
        image = image.filter(ImageFilter.SHARPEN)
        deskew_angle = _estimate_deskew_angle(image)
        if deskew_angle:
            image = image.rotate(deskew_angle, expand=True, fillcolor=255)
        image.save(target, format="PNG", optimize=True)
    return {"deskew_angle": deskew_angle, "path": str(target)}


def _detect_page_rotation(
    tesseract: str,
    image: Path,
    *,
    tessdata_prefix: str,
    languages: list[str],
) -> int:
    if "osd" not in languages:
        return 0
    try:
        completed = _run_tool(
            [tesseract, str(image), "stdout", "--psm", "0", "-l", "osd"],
            tessdata_prefix=tessdata_prefix,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return 0
    match = re.search(r"Rotate:\s*(0|90|180|270)", completed.stdout + completed.stderr)
    return int(match.group(1)) if match else 0


def ocr_pdf_pages(
    data: bytes,
    page_count: int,
    page_numbers: list[int] | None = None,
) -> list[str]:
    status = pdf_ocr_status()
    if not status["available"]:
        raise ValueError("PDF OCR 環境未就緒：" + status["message"])
    requested_pages = list(page_numbers or range(1, page_count + 1))
    if len(requested_pages) > status["max_pages"]:
        raise ValueError(
            f"本次需 OCR {len(requested_pages)} 頁，超過安全上限 "
            f"{status['max_pages']} 頁；請先拆分檔案"
        )
    if any(page < 1 or page > page_count for page in requested_pages):
        raise ValueError("PDF OCR 頁碼超出文件範圍")

    tesseract = status["tesseract"]["path"]
    pdftoppm = status["pdftoppm"]["path"]
    tessdata_prefix = status["tessdata_prefix"]
    with tempfile.TemporaryDirectory(prefix="bdbu_pdf_ocr_") as temp_name:
        temp = Path(temp_name)
        source = temp / "source.pdf"
        source.write_bytes(data)
        pages: list[str] = []
        for page_number in requested_pages:
            prefix = temp / f"page-{page_number}"
            rendered = _run_tool(
                [
                    pdftoppm, "-png", "-r", str(status["dpi"]),
                    "-f", str(page_number), "-l", str(page_number),
                    "-singlefile", str(source), str(prefix),
                ],
                tessdata_prefix=tessdata_prefix,
                timeout=180,
            )
            raw_image = prefix.with_suffix(".png")
            if rendered.returncode != 0 or not raw_image.is_file():
                raise ValueError(
                    f"PDF 第 {page_number} 頁 OCR 前置渲染失敗："
                    + (rendered.stderr or rendered.stdout).strip()[:300]
                )
            ocr_image = raw_image
            if status["preprocess"]:
                ocr_image = temp / f"page-{page_number}-prepared.png"
                preprocess_ocr_image(raw_image, ocr_image)
            if status["auto_rotate"]:
                rotation = _detect_page_rotation(
                    tesseract,
                    ocr_image,
                    tessdata_prefix=tessdata_prefix,
                    languages=status["installed_languages"],
                )
                if rotation:
                    with Image.open(ocr_image) as opened:
                        opened.rotate(-rotation, expand=True, fillcolor=255).save(ocr_image, "PNG")
            completed = _run_tool(
                [
                    tesseract, str(ocr_image), "stdout", "-l", status["languages"],
                    "--psm", str(status["psm"]), "--dpi", str(status["dpi"]),
                ],
                tessdata_prefix=tessdata_prefix,
                timeout=180,
            )
            if completed.returncode != 0:
                raise ValueError(
                    f"PDF 第 {page_number} 頁 Tesseract OCR 失敗："
                    + (completed.stderr or completed.stdout).strip()[:300]
                )
            text = completed.stdout.strip()
            quality = assess_ocr_text(text)
            if quality["status"] == "failed":
                raise ValueError(
                    f"PDF 第 {page_number} 頁 OCR 品質不足："
                    + "、".join(quality["reasons"])
                )
            pages.append(text)
        return pages
