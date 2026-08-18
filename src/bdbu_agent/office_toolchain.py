import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from lxml import etree as ET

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

WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
COMPATIBILITY_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
KNOWN_WORD_PREFIXES = {
    "w14": "http://schemas.microsoft.com/office/word/2010/wordml",
    "wp14": "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing",
    "w15": "http://schemas.microsoft.com/office/word/2012/wordml",
    "w16": "http://schemas.microsoft.com/office/word/2018/wordml",
    "w16cid": "http://schemas.microsoft.com/office/word/2016/wordml/cid",
    "w16cex": "http://schemas.microsoft.com/office/word/2018/wordml/cex",
    "w16du": "http://schemas.microsoft.com/office/word/2023/wordml/word16du",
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
                except ET.XMLSyntaxError:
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


def validate_docx_package(data: bytes) -> dict:
    """Reject packages that tolerant readers repair but Microsoft Word rejects."""
    required = {"[Content_Types].xml", "_rels/.rels", "word/document.xml", "word/_rels/document.xml.rels", "word/styles.xml"}
    errors = []
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        corrupt = archive.testzip()
        if corrupt:
            errors.append(f"ZIP CRC 錯誤：{corrupt}")
        missing = sorted(required - set(archive.namelist()))
        if missing:
            errors.append("缺少必要元件：" + "、".join(missing))
        for name in archive.namelist():
            if not (name.endswith(".xml") or name.endswith(".rels")):
                continue
            try:
                root = ET.fromstring(archive.read(name))
            except ET.XMLSyntaxError as exc:
                errors.append(f"{name} XML 無效：{exc}")
                continue
            for element in root.iter():
                ignorable = element.get("{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable")
                if not ignorable:
                    continue
                namespace_map = {}
                current = element
                while current is not None:
                    namespace_map.update({key: value for key, value in (current.nsmap or {}).items() if key})
                    current = current.getparent()
                unresolved = sorted(prefix for prefix in ignorable.split() if prefix not in namespace_map)
                if unresolved:
                    errors.append(f"{name} mc:Ignorable 未宣告：{', '.join(unresolved)}")
    if errors:
        raise ValueError("Word OOXML 完整性驗證失敗：" + "；".join(errors[:12]))
    return {"status": "valid", "errors": [], "required_parts": len(required)}


def audit_docx_template_fidelity(reference: bytes, output: bytes) -> dict:
    """Prove that a template fill changed text in document.xml only."""
    with zipfile.ZipFile(BytesIO(reference), "r") as before, zipfile.ZipFile(BytesIO(output), "r") as after:
        before_names = set(before.namelist())
        after_names = set(after.namelist())
        if before_names != after_names:
            raise ValueError("DOCX template package parts were added or removed")
        changed_parts = sorted(
            name for name in before_names if before.read(name) != after.read(name)
        )
        unexpected = [name for name in changed_parts if name != "word/document.xml"]
        if unexpected:
            raise ValueError(f"DOCX template preserve-only parts changed: {unexpected}")
        before_root = ET.fromstring(before.read("word/document.xml"))
        after_root = ET.fromstring(after.read("word/document.xml"))
    structural_tags = {
        "tables": f"{{{WORD_NS}}}tbl",
        "drawings": f"{{{WORD_NS}}}drawing",
        "sections": f"{{{WORD_NS}}}sectPr",
        "content_controls": f"{{{WORD_NS}}}sdt",
        "bookmarks": f"{{{WORD_NS}}}bookmarkStart",
    }
    structures = {}
    for label, tag in structural_tags.items():
        before_count = sum(1 for _ in before_root.iter(tag))
        after_count = sum(1 for _ in after_root.iter(tag))
        if before_count != after_count:
            raise ValueError(f"DOCX template {label} changed: {before_count} -> {after_count}")
        structures[label] = before_count
    return {"status": "preserved", "changed_parts": changed_parts, "structures": structures}


def repair_docx_compatibility_namespaces(data: bytes) -> tuple[bytes, dict]:
    """Repair legacy outputs whose mc:Ignorable prefixes were undeclared."""
    source = BytesIO(data)
    output = BytesIO()
    repaired_parts: list[str] = []
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            payload = zin.read(item.filename)
            if item.filename.endswith((".xml", ".rels")):
                root = ET.fromstring(payload)
                missing: set[str] = set()
                for element in root.iter():
                    ignorable = element.get(f"{{{COMPATIBILITY_NS}}}Ignorable", "")
                    missing.update(
                        prefix for prefix in ignorable.split()
                        if prefix not in (element.nsmap or {}) and prefix in KNOWN_WORD_PREFIXES
                    )
                if missing:
                    nsmap = dict(root.nsmap or {})
                    nsmap.update({prefix: KNOWN_WORD_PREFIXES[prefix] for prefix in sorted(missing)})
                    replacement = ET.Element(root.tag, nsmap=nsmap)
                    replacement.attrib.update(root.attrib)
                    replacement.text = root.text
                    replacement.tail = root.tail
                    for child in list(root):
                        replacement.append(child)
                    payload = ET.tostring(replacement, encoding="utf-8", xml_declaration=True)
                    repaired_parts.append(item.filename)
            zout.writestr(item, payload)
    repaired = output.getvalue()
    validation = validate_docx_package(repaired)
    return repaired, {"repaired_parts": repaired_parts, "validation": validation}


def _generated_content_blocks(content: str) -> list[str]:
    """Turn model-authored Markdown into blocks suitable for existing Word slots."""
    blocks: list[str] = []
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(("<<<FILE:", "<<<END_FILE>>>", "```")):
            continue
        if re.fullmatch(r"\|?(?:\s*:?-{3,}:?\s*\|)+\s*", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            blocks.extend(cell for cell in cells if cell)
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)
        if line:
            blocks.append(line)
    return blocks


def _generated_structured_blocks(content: str) -> list[dict]:
    structured: list[dict] = []
    current_section = ""
    explicit_section = ""
    current_explicit = False
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(("<<<FILE:", "<<<END_FILE>>>", "```")):
            continue
        section_marker = re.fullmatch(r"\[\[SECTION:([^\]]+)\]\]", line, re.IGNORECASE)
        if section_marker:
            explicit_section = _normalize_slot_id(section_marker.group(1))
            current_section = explicit_section
            current_explicit = True
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            text = re.sub(r"\*\*(.*?)\*\*", r"\1", heading.group(2)).strip()
            used_explicit_marker = bool(explicit_section)
            current_section = explicit_section or _normalize_slot_id(text)
            current_explicit = used_explicit_marker
            explicit_section = ""
            structured.append({
                "text": text, "kind": "heading", "level": len(heading.group(1)),
                "section_id": current_section, "explicit_target": current_explicit,
            })
            continue
        if re.fullmatch(r"\|?(?:\s*:?-{3,}:?\s*\|)+\s*", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            for cell in (cell.strip() for cell in line.strip("|").split("|")):
                if cell:
                    structured.append({
                        "text": cell, "kind": "body", "level": None,
                        "section_id": current_section, "explicit_target": current_explicit,
                    })
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
        line = re.sub(r"__(.*?)__", r"\1", line)
        if line:
            structured.append({
                "text": line, "kind": "body", "level": None,
                "section_id": current_section, "explicit_target": current_explicit,
            })
    return structured


def _normalize_slot_id(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).lower())


def _paragraph_stable_locator(paragraph: ET._Element, text: str, is_heading: bool) -> tuple[str, str]:
    current = paragraph
    while current is not None:
        if current.tag == f"{{{WORD_NS}}}sdt":
            tag = current.find(f"{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}tag")
            alias = current.find(f"{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}alias")
            marker = tag if tag is not None else alias
            if marker is not None and marker.get(f"{{{WORD_NS}}}val"):
                return _normalize_slot_id(marker.get(f"{{{WORD_NS}}}val")), "content_control"
        current = current.getparent()
    bookmark = paragraph.find(f".//{{{WORD_NS}}}bookmarkStart")
    if bookmark is not None:
        name = bookmark.get(f"{{{WORD_NS}}}name", "")
        if name and not name.startswith("_"):
            return _normalize_slot_id(name), "bookmark"
    return (_normalize_slot_id(text), "heading") if is_heading else ("", "")


def _paragraph_stable_id(paragraph: ET._Element, text: str, is_heading: bool) -> str:
    return _paragraph_stable_locator(paragraph, text, is_heading)[0]


def extract_docx_section_map(data: bytes, max_sections: int = 250) -> list[dict]:
    """Return stable template anchors for chapter-aware generation.

    Content-control tags/aliases and bookmarks take priority. Heading text is a
    deterministic fallback so old templates work without being redesigned.
    """
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        if "word/document.xml" not in archive.namelist():
            return []
        root = ET.fromstring(archive.read("word/document.xml"))
    sections: list[dict] = []
    seen: set[str] = set()
    for paragraph in root.iter(f"{{{WORD_NS}}}p"):
        nodes = [node for node in paragraph.iter(f"{{{WORD_NS}}}t") if node.text]
        if not nodes:
            continue
        text = "".join(node.text or "" for node in nodes).strip()
        style = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
        style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
        normalized_style = style_id.lower().replace(" ", "")
        is_heading = "heading" in normalized_style or "title" in normalized_style or "標題" in style_id
        stable_id = _paragraph_stable_id(paragraph, text, is_heading)
        if not stable_id or stable_id in seen:
            continue
        source = "heading"
        current = paragraph
        while current is not None:
            if current.tag == f"{{{WORD_NS}}}sdt":
                source = "content_control"
                break
            current = current.getparent()
        if source == "heading" and paragraph.find(f".//{{{WORD_NS}}}bookmarkStart") is not None:
            source = "bookmark"
        sections.append({"section_id": stable_id, "title": text, "source": source})
        seen.add(stable_id)
        if len(sections) >= max_sections:
            break
    return sections


def _set_word_text(nodes: list[ET.Element], value: str) -> int:
    original = "".join(node.text or "" for node in nodes)
    if original == value:
        return 0
    nodes[0].text = value
    if value[:1].isspace() or value[-1:].isspace():
        nodes[0].set(XML_SPACE, "preserve")
    else:
        nodes[0].attrib.pop(XML_SPACE, None)
    for node in nodes[1:]:
        node.text = ""
    return 1


def apply_generated_content_to_docx(data: bytes, content: str) -> tuple[bytes, dict]:
    """Fill an existing DOCX locally without asking a model for replacement JSON.

    Existing paragraphs, tables, styles, headers, footers and section settings stay
    in the package. Generated blocks are written into the template's body text
    slots in document order. This is deliberately deterministic and fast.
    """
    structured_blocks = _generated_structured_blocks(content)
    if not structured_blocks:
        raise ValueError("模型沒有產生可寫入 Word 的內容")

    source = BytesIO(data)
    output = BytesIO()
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        if "word/document.xml" not in zin.namelist():
            raise ValueError("範本不是有效的 DOCX 文件")
        document_payload = zin.read("word/document.xml")
        root = ET.fromstring(document_payload)
        paragraph_slots: list[dict] = []
        current_section = ""
        for paragraph in root.iter(f"{{{WORD_NS}}}p"):
            if any(node.tag in {f"{{{WORD_NS}}}instrText", f"{{{WORD_NS}}}fldChar"} for node in paragraph.iter()):
                continue
            nodes = [node for node in paragraph.iter(f"{{{WORD_NS}}}t") if node.text]
            if nodes:
                style = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
                style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
                normalized_style = style_id.lower().replace(" ", "")
                if normalized_style.startswith("toc"):
                    continue
                is_heading = "heading" in normalized_style or "title" in normalized_style or "標題" in style_id
                original_text = "".join(node.text or "" for node in nodes)
                stable_id, locator_type = _paragraph_stable_locator(paragraph, original_text, is_heading)
                if is_heading and stable_id:
                    current_section = stable_id
                paragraph_slots.append({
                    "nodes": nodes,
                    "kind": "heading" if is_heading else "body",
                    "slot_id": stable_id,
                    "section_id": stable_id or current_section,
                    "locator_type": locator_type,
                })
        if not paragraph_slots:
            raise ValueError("Word 範本中沒有可寫入的文字段落")

        generated_by_kind = {
            kind: [item["text"] for item in structured_blocks if item["kind"] == kind]
            for kind in ("heading", "body")
        }
        assignments: dict[int, str] = {}
        matched_stable_slots = 0
        consumed: set[int] = set()
        overflow_by_kind = {"heading": 0, "body": 0}
        section_slots: dict[tuple[str, str], list[dict]] = {}
        for slot in paragraph_slots:
            section_id = slot.get("slot_id") if slot.get("locator_type") in {"content_control", "bookmark"} else slot.get("section_id")
            if not section_id:
                continue
            section_slots.setdefault((section_id, slot["kind"]), []).append(slot)

        for section_id in dict.fromkeys(
            item.get("section_id") for item in structured_blocks
            if item.get("section_id") and item.get("explicit_target")
        ):
            for kind in ("heading", "body"):
                values = [
                    (index, item["text"]) for index, item in enumerate(structured_blocks)
                    if index not in consumed and item["kind"] == kind
                    and item.get("section_id") == section_id and item.get("explicit_target")
                ]
                slots = section_slots.get((section_id, kind), [])
                if not slots or not values:
                    overflow_by_kind[kind] += len(values)
                    continue
                for slot, (index, value) in zip(slots, values):
                    assignments[id(slot)] = value
                    consumed.add(index)
                    matched_stable_slots += 1
                overflow = max(0, len(values) - len(slots))
                overflow_by_kind[kind] += overflow
                if overflow:
                    tail = [value for _, value in values[len(slots) - 1 :]]
                    assignments[id(slots[-1])] = "\n\n".join(tail)
                    consumed.update(index for index, _ in values[len(slots) :])

        if not assignments:
            raise ValueError(
                "Word template has no explicitly matched content control, bookmark, or [[SECTION:id]] target"
            )

        unmatched = [
            item for index, item in enumerate(structured_blocks)
            if item.get("explicit_target") and index not in consumed
        ]
        if unmatched:
            unmatched_ids = sorted({item.get("section_id", "") for item in unmatched})
            raise ValueError(f"Word template contains no safe target for sections: {unmatched_ids}")

        changed_nodes = 0
        for slot in paragraph_slots:
            if id(slot) not in assignments:
                continue
            changed_nodes += _set_word_text(slot["nodes"], assignments[id(slot)])

        replacement_payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        for item in zin.infolist():
            payload = replacement_payload if item.filename == "word/document.xml" else zin.read(item.filename)
            zout.writestr(item, payload)

    return output.getvalue(), {
        "mode": "local_structured_fill",
        "model_calls": 0,
        "template_slots": len(paragraph_slots),
        "strategy": "explicit_stable_slots_only",
        "matched_stable_slots": matched_stable_slots,
        "content_blocks": len(structured_blocks),
        "heading_blocks": len(generated_by_kind["heading"]),
        "body_blocks": len(generated_by_kind["body"]),
        "changed_nodes": changed_nodes,
        "preserved_slots": len(paragraph_slots) - len(assignments),
        "cleared_slots": 0,
        "overflow_blocks": sum(overflow_by_kind.values()),
        "overflow_by_kind": overflow_by_kind,
        "changed_parts": ["word/document.xml"],
    }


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
            except ET.XMLSyntaxError:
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
        qa_issues = []
        try:
            rendered_reader = PdfReader(BytesIO(result["pdf"]))
            extracted_pages = [page.extract_text() or "" for page in rendered_reader.pages]
            unresolved_patterns = {
                "Markdown bold markers": r"\*\*",
                "Markdown code fences": r"```",
                "LaTeX command text": r"\\(?:rightarrow|leftarrow|begin|end)\b",
                "section markers": r"\[\[SECTION:[^\]]+\]\]",
            }
            joined_text = "\n".join(extracted_pages)
            for label, pattern in unresolved_patterns.items():
                if re.search(pattern, joined_text, re.IGNORECASE):
                    qa_issues.append(f"unresolved {label}")
            blank_pages = [index + 1 for index, text in enumerate(extracted_pages) if len(text.strip()) < 5]
            if len(blank_pages) > max(1, len(extracted_pages) // 10):
                qa_issues.append(f"excess blank pages: {blank_pages}")
        except Exception as exc:
            qa_issues.append(f"PDF text QA failed: {exc}")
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
            if qa_issues:
                result.update(
                    status="qa_failed",
                    message="Render QA rejected the document: " + "; ".join(qa_issues),
                    images=images,
                    issues=qa_issues,
                )
            else:
                result.update(status="rendered", message=f"已渲染 {len(images)} 頁供視覺檢查。", images=images)
        else:
            result.update(status="pdf_only", message="PDF 已產生，但頁面 PNG 渲染失敗：" + (completed.stderr or completed.stdout))
    return result


def convert_docx_to_pdf(data: bytes, filename: str, prefer_word: bool = True) -> tuple[bytes, dict]:
    """Convert a populated DOCX to PDF without rebuilding its layout.

    Microsoft Word is preferred on Windows for maximum fidelity. LibreOffice
    is a deterministic cross-platform fallback for Windows and macOS.
    """
    if Path(filename).suffix.lower() != ".docx":
        raise ValueError("DOCX input is required for template-preserving PDF conversion")
    attempts = []
    with tempfile.TemporaryDirectory(prefix="bdbu_docx_pdf_") as temp_name:
        temp = Path(temp_name)
        source = temp / "template-output.docx"
        target = temp / "template-output.pdf"
        source.write_bytes(data)

        if prefer_word and os.name == "nt":
            powershell = shutil.which("powershell.exe") or shutil.which("powershell")
            if powershell:
                script = temp / "export_word_pdf.ps1"
                script.write_text(
                    "param([string]$InputDocx,[string]$OutputPdf)\n"
                    "$word = $null\n$doc = $null\n"
                    "try {\n"
                    "  $word = New-Object -ComObject Word.Application\n"
                    "  $word.Visible = $false\n  $word.DisplayAlerts = 0\n"
                    "  $doc = $word.Documents.Open($InputDocx, $false, $true)\n"
                    "  $doc.ExportAsFixedFormat($OutputPdf, 17)\n"
                    "} finally {\n"
                    "  if ($doc -ne $null) { $doc.Close($false) }\n"
                    "  if ($word -ne $null) { $word.Quit() }\n"
                    "}\n",
                    encoding="utf-8-sig",
                )
                try:
                    completed = subprocess.run(
                        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), str(source), str(target)],
                        capture_output=True,
                        text=True,
                        timeout=180,
                    )
                    attempts.append({"engine": "microsoft_word", "returncode": completed.returncode})
                    if completed.returncode == 0 and target.is_file() and target.stat().st_size:
                        return target.read_bytes(), {"engine": "microsoft_word", "attempts": attempts}
                except (OSError, subprocess.TimeoutExpired) as exc:
                    attempts.append({"engine": "microsoft_word", "error": str(exc)})

        soffice = _find_tool("soffice", [
            "C:/Program Files/LibreOffice/program/soffice.exe",
            "C:/Program Files (x86)/LibreOffice/program/soffice.exe",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        ]) or shutil.which("libreoffice")
        if not soffice:
            raise RuntimeError(f"No DOCX-to-PDF engine is available: {attempts}")
        profile = temp / f"lo_profile_{uuid.uuid4().hex}"
        completed = subprocess.run(
            _tool_command(
                soffice,
                ["--headless", f"-env:UserInstallation={profile.as_uri()}", "--convert-to", "pdf", "--outdir", str(temp), str(source)],
            ),
            capture_output=True,
            text=True,
            timeout=180,
        )
        attempts.append({"engine": "libreoffice", "returncode": completed.returncode})
        if completed.returncode != 0 or not target.is_file() or not target.stat().st_size:
            raise RuntimeError("DOCX-to-PDF conversion failed: " + (completed.stderr or completed.stdout or str(attempts)))
        return target.read_bytes(), {"engine": "libreoffice", "attempts": attempts}


def parse_replacement_json(text: str) -> dict[str, str]:
    parsed = json.loads(text)
    if "replacements" in parsed:
        parsed = parsed["replacements"]
    if not isinstance(parsed, dict):
        raise ValueError("替換規則必須是 JSON 物件")
    return {str(key): str(value) for key, value in parsed.items()}
