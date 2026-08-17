import json
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

from pypdf import PdfReader, PdfWriter


SUPPORTED_TEMPLATE_EXTENSIONS = {".docx", ".pptx", ".xlsx", ".pdf"}
XML_TEXT_TAGS = {
    ".docx": {"{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"},
    ".pptx": {"{http://schemas.openxmlformats.org/drawingml/2006/main}t"},
    ".xlsx": {
        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t",
        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}v",
    },
}

XML_CONTAINER_TAGS = {
    ".docx": {"{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"},
    ".pptx": {"{http://schemas.openxmlformats.org/drawingml/2006/main}p"},
    ".xlsx": {
        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}c",
        "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si",
    },
}


def _find_tool(name: str, candidates: list[str]) -> str | None:
    discovered = shutil.which(name)
    if discovered:
        return discovered
    return next((candidate for candidate in candidates if Path(candidate).exists()), None)


def _tool_command(executable: str, arguments: list[str]) -> list[str]:
    if executable.lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/d", "/c", executable, *arguments]
    return [executable, *arguments]


def _replace_node_group(nodes: list[ET.Element], replacements: dict[str, str]) -> int:
    changed = 0
    for node in nodes:
        original = node.text or ""
        updated = original
        for old, new in replacements.items():
            updated = updated.replace(old, str(new))
        if updated != original:
            node.text = updated
            changed += 1

    # Handle placeholders split across multiple formatted runs while retaining
    # the first run's formatting and leaving all surrounding XML untouched.
    for old, new in replacements.items():
        while True:
            combined = "".join(node.text or "" for node in nodes)
            start = combined.find(old)
            if start < 0:
                break
            end = start + len(old)
            cursor = 0
            touched = []
            for node in nodes:
                node_start, node_end = cursor, cursor + len(node.text or "")
                if node_end > start and node_start < end:
                    touched.append((node, node_start, node_end))
                cursor = node_end
            if not touched:
                break
            first, first_start, _ = touched[0]
            last, _, last_end = touched[-1]
            prefix = (first.text or "")[: max(0, start - first_start)]
            suffix = (last.text or "")[max(0, end - (last_end - len(last.text or ""))) :]
            first.text = prefix + str(new) + suffix
            for node, _, _ in touched[1:]:
                node.text = ""
            changed += 1
    return changed


def _replace_in_text_nodes(
    root: ET.Element,
    replacements: dict[str, str],
    allowed_tags: set[str],
    container_tags: set[str],
) -> int:
    """Replace split placeholders only inside one paragraph or spreadsheet cell.

    Concatenating every text node in an XML part can accidentally join text from
    separate paragraphs, slides, or cells and replace content across boundaries.
    """
    changed = 0
    handled: set[int] = set()
    for container in root.iter():
        if container.tag not in container_tags:
            continue
        nodes = [node for node in container.iter() if node.tag in allowed_tags and node.text]
        if not nodes:
            continue
        changed += _replace_node_group(nodes, replacements)
        handled.update(map(id, nodes))

    # Some valid OOXML text nodes may not use the common containers above. They
    # still support ordinary in-node replacement, but never cross-node joining.
    for node in root.iter():
        if node.tag in allowed_tags and node.text and id(node) not in handled:
            changed += _replace_node_group([node], replacements)
    return changed


def apply_ooxml_template(data: bytes, suffix: str, replacements: dict[str, str]) -> tuple[bytes, dict]:
    suffix = suffix.lower()
    if suffix not in XML_TEXT_TAGS:
        raise ValueError("僅支援 DOCX、PPTX 與 XLSX OOXML 套版")
    source = BytesIO(data)
    output = BytesIO()
    changed_parts, changed_nodes = [], 0
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            payload = zin.read(item.filename)
            should_edit = item.filename.endswith(".xml") and (
                (suffix == ".docx" and item.filename.startswith("word/"))
                or (suffix == ".pptx" and item.filename.startswith("ppt/"))
                or (suffix == ".xlsx" and item.filename.startswith("xl/"))
            )
            if should_edit:
                try:
                    root = ET.fromstring(payload)
                    count = _replace_in_text_nodes(
                        root,
                        replacements,
                        XML_TEXT_TAGS[suffix],
                        XML_CONTAINER_TAGS[suffix],
                    )
                    if count:
                        payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                        changed_parts.append(item.filename)
                        changed_nodes += count
                except ET.ParseError:
                    pass
            zout.writestr(item, payload)
    return output.getvalue(), {"changed_parts": changed_parts, "changed_nodes": changed_nodes}


def fill_pdf_form(data: bytes, replacements: dict[str, str]) -> tuple[bytes, dict]:
    reader = PdfReader(BytesIO(data))
    fields = reader.get_fields() or {}
    matched = {key: value for key, value in replacements.items() if key in fields}
    if not matched:
        raise ValueError("PDF 沒有符合的表單欄位；一般 PDF 版面不能以文字替換方式保真編輯。")
    writer = PdfWriter()
    writer.clone_document_from_reader(reader)
    writer.update_page_form_field_values(None, matched, auto_regenerate=True)
    output = BytesIO()
    writer.write(output)
    return output.getvalue(), {"fields_found": sorted(fields), "fields_updated": sorted(matched)}


def apply_template(data: bytes, filename: str, replacements: dict[str, str]) -> tuple[bytes, dict]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return fill_pdf_form(data, replacements)
    return apply_ooxml_template(data, suffix, replacements)


def extract_template_text(data: bytes, filename: str, max_chars: int = 100000) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        fields = sorted((reader.get_fields() or {}).keys())
        pages = "\n".join(page.extract_text() or "" for page in reader.pages)
        return ("PDF表單欄位：" + "、".join(fields) + "\n" + pages)[:max_chars]
    if suffix not in XML_TEXT_TAGS:
        raise ValueError("不支援的範本格式")
    parts = []
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        for name in archive.namelist():
            if not name.endswith(".xml"):
                continue
            if not ((suffix == ".docx" and name.startswith("word/")) or (suffix == ".pptx" and name.startswith("ppt/")) or (suffix == ".xlsx" and name.startswith("xl/"))):
                continue
            try:
                root = ET.fromstring(archive.read(name))
                texts = [node.text for node in root.iter() if node.tag in XML_TEXT_TAGS[suffix] and node.text]
                if texts:
                    parts.append(f"[{name}]\n" + "\n".join(texts))
            except ET.ParseError:
                continue
            if sum(len(part) for part in parts) >= max_chars:
                break
    return "\n\n".join(parts)[:max_chars]


def render_preview(data: bytes, filename: str) -> dict:
    suffix = Path(filename).suffix.lower()
    result = {"status": "not_available", "message": "未找到可用的渲染工具", "images": [], "pdf": None}
    with tempfile.TemporaryDirectory(prefix="bdbu_document_qa_") as temp_name:
        temp = Path(temp_name)
        source = temp / Path(filename).name
        source.write_bytes(data)
        pdf_path = source if suffix == ".pdf" else None
        if suffix != ".pdf":
            soffice = _find_tool("soffice", [
                "C:/Program Files/LibreOffice/program/soffice.exe",
                "C:/Program Files (x86)/LibreOffice/program/soffice.exe",
                "/Applications/LibreOffice.app/Contents/MacOS/soffice",
            ]) or shutil.which("libreoffice")
            if not soffice:
                result["message"] = "找不到 LibreOffice，已完成結構檢查但無法進行視覺渲染。"
                return result
            profile = temp / f"lo_profile_{uuid.uuid4().hex}"
            completed = subprocess.run(
                _tool_command(soffice, ["--headless", f"-env:UserInstallation={profile.as_uri()}", "--convert-to", "pdf", "--outdir", str(temp), str(source)]),
                capture_output=True, text=True, timeout=120,
            )
            candidate = temp / f"{source.stem}.pdf"
            if completed.returncode != 0 or not candidate.exists():
                result["message"] = "LibreOffice 轉檔失敗：" + (completed.stderr or completed.stdout)
                return result
            pdf_path = candidate
        result["pdf"] = pdf_path.read_bytes()
        pdftoppm = _find_tool("pdftoppm.exe", [
            str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe"),
        ]) or _find_tool("pdftoppm", [])
        if not pdftoppm:
            result.update(status="pdf_only", message="已產生 QA PDF，但找不到 Poppler，無法產生逐頁 PNG。")
            return result
        prefix = temp / "page"
        completed = subprocess.run(_tool_command(pdftoppm, ["-png", "-r", "120", str(pdf_path), str(prefix)]), capture_output=True, text=True, timeout=180)
        images = [path.read_bytes() for path in sorted(temp.glob("page-*.png"))]
        if completed.returncode == 0 and images:
            result.update(status="rendered", message=f"已渲染 {len(images)} 頁供視覺檢查。", images=images)
        else:
            result.update(status="pdf_only", message="PDF 已產生，但頁面 PNG 渲染失敗：" + (completed.stderr or completed.stdout))
    return result


def parse_replacement_json(text: str) -> dict[str, str]:
    parsed = json.loads(text)
    if "replacements" in parsed:
        parsed = parsed["replacements"]
    if not isinstance(parsed, dict):
        raise ValueError("替換規則必須是 JSON 物件")
    return {str(key): str(value) for key, value in parsed.items()}
