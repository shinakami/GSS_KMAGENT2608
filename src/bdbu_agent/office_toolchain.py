import json
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from functools import lru_cache
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from lxml import etree as ET
from docx import Document
from docx.shared import Inches

from pypdf import PdfReader, PdfWriter

from .document_ir import DocumentIR, document_ir_to_writer_text, normalize_document_text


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
WORD_2010_NS = "http://schemas.microsoft.com/office/word/2010/wordml"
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


def audit_docx_template_fidelity(
    reference: bytes,
    output: bytes,
    *,
    allow_structural_growth: bool = False,
) -> dict:
    """Prove that template structure was preserved, allowing approved enrichments."""
    with zipfile.ZipFile(BytesIO(reference), "r") as before, zipfile.ZipFile(BytesIO(output), "r") as after:
        before_names = set(before.namelist())
        after_names = set(after.namelist())
        removed_parts = sorted(before_names - after_names)
        added_parts = sorted(after_names - before_names)
        unexpected_added = [name for name in added_parts if not name.startswith("word/media/")]
        if removed_parts or unexpected_added:
            raise ValueError(
                f"DOCX template package parts changed unexpectedly: removed={removed_parts}, added={unexpected_added}"
            )
        changed_parts = sorted(
            name for name in before_names & after_names if before.read(name) != after.read(name)
        )
        approved_parts = {
            "word/document.xml", "word/settings.xml", "word/_rels/document.xml.rels",
            "[Content_Types].xml",
        }
        unexpected = [name for name in changed_parts if name not in approved_parts]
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
        growth_allowed = label == "drawings" or (
            allow_structural_growth and label in {"tables", "content_controls", "bookmarks"}
        )
        if growth_allowed and after_count >= before_count:
            structures[label] = after_count
            continue
        if before_count != after_count:
            raise ValueError(f"DOCX template {label} changed: {before_count} -> {after_count}")
        structures[label] = before_count
    return {
        "status": "preserved",
        "allow_structural_growth": allow_structural_growth,
        "changed_parts": changed_parts,
        "added_parts": added_parts,
        "structures": structures,
    }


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


def _plain_word_text(value: str) -> str:
    """Convert common model-authored Markdown/LaTeX inline syntax to plain Word text."""
    return normalize_document_text(value)


def apply_document_ir_to_docx(
    data: bytes,
    document: DocumentIR,
    *,
    allowed_table_ids: list[str] | tuple[str, ...] = (),
    document_strategy: str = "完整內容優先",
) -> tuple[bytes, dict]:
    """Write typed blocks directly; model-authored marker text is never reparsed."""
    allowed = {_normalize_slot_id(item) for item in allowed_table_ids}
    structured_blocks: list[dict] = []
    generated_tables: list[dict] = []
    for section in document.sections:
        section_id = _normalize_slot_id(section.section_id)
        for block in section.blocks:
            if block.type == "heading":
                structured_blocks.append({
                    "text": _plain_word_text(block.text),
                    "kind": "heading",
                    "level": max(1, min(6, block.level or 1)),
                    "section_id": section_id,
                    "explicit_target": True,
                    "block_id": block.block_id,
                })
            elif block.type in {"paragraph", "list_item"}:
                structured_blocks.append({
                    "text": _plain_word_text(block.text),
                    "kind": "body",
                    "level": None,
                    "section_id": section_id,
                    "explicit_target": True,
                    "block_id": block.block_id,
                })
            elif block.type == "table" and _normalize_slot_id(block.table_id) in allowed:
                headers = [_normalize_slot_id(item) for item in block.headers]
                generated_tables.append({
                    "table_id": _normalize_slot_id(block.table_id),
                    "headers": headers,
                    "rows": [
                        {
                            headers[index]: _plain_word_text(value)
                            for index, value in enumerate(row)
                            if index < len(headers)
                        }
                        for row in block.rows
                    ],
                    "block_id": block.block_id,
                })
    output, audit = apply_generated_content_to_docx(
        data,
        "",
        document_strategy,
        structured_blocks=structured_blocks,
        generated_tables=generated_tables,
    )
    audit["input_contract"] = "DocumentIR"
    audit["document_ir_schema_version"] = document.schema_version
    audit["document_ir_warnings"] = list(document.warnings)
    return output, audit


def _generated_content_blocks(content: str) -> list[str]:
    """Turn model-authored Markdown into blocks suitable for existing Word slots."""
    blocks: list[str] = []
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(("<<<FILE:", "<<<END_FILE>>>", "```")):
            continue
        if re.fullmatch(r"-{3,}", line) or re.fullmatch(r"\|?(?:\s*:?-{3,}:?\s*\|)+\s*", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            blocks.extend(_plain_word_text(cell) for cell in cells if cell)
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = _plain_word_text(line)
        if line:
            blocks.append(line)
    return blocks


def _generated_structured_blocks(content: str) -> list[dict]:
    structured: list[dict] = []
    current_section = ""
    explicit_section = ""
    current_explicit = False
    in_table = False
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line or line.startswith(("<<<FILE:", "<<<END_FILE>>>", "```")):
            continue
        if re.fullmatch(r"\[\[TABLE:[^\]]+\]\]", line, re.IGNORECASE):
            in_table = True
            continue
        if re.fullmatch(r"\[\[END_TABLE\]\]", line, re.IGNORECASE):
            in_table = False
            continue
        if re.fullmatch(r"\[\[(?:FIELD|IMAGE):[^\]]+\]\](?:\s+.*)?", line, re.IGNORECASE):
            continue
        section_marker = re.fullmatch(r"\[\[SECTION:([^\]]+)\]\]", line, re.IGNORECASE)
        if section_marker:
            in_table = False
            explicit_section = _normalize_slot_id(section_marker.group(1))
            current_section = explicit_section
            current_explicit = True
            continue
        if in_table:
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            text = _plain_word_text(heading.group(2))
            used_explicit_marker = bool(explicit_section)
            current_section = explicit_section or _normalize_slot_id(text)
            current_explicit = used_explicit_marker
            explicit_section = ""
            structured.append({
                "text": text, "kind": "heading", "level": len(heading.group(1)),
                "section_id": current_section, "explicit_target": current_explicit,
            })
            continue
        if re.fullmatch(r"-{3,}", line) or re.fullmatch(r"\|?(?:\s*:?-{3,}:?\s*\|)+\s*", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            # Tables are writable only through [[TABLE:id]] / [[FIELD:id.field]].
            # Treating an uncontracted Markdown row as prose can overwrite a
            # visually unrelated Word table cell.
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        line = _plain_word_text(line)
        if line:
            structured.append({
                "text": line, "kind": "body", "level": None,
                "section_id": current_section, "explicit_target": current_explicit,
            })
    return structured


def _split_markdown_row(line: str) -> list[str]:
    return [_plain_word_text(cell.strip()) for cell in line.strip().strip("|").split("|")]


def _generated_table_blocks(content: str) -> list[dict]:
    """Parse explicit table and field markers emitted by the chapter protocol."""
    tables: list[dict] = []
    active: dict | None = None
    for raw_line in str(content).replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        table_marker = re.fullmatch(r"\[\[TABLE:([^\]]+)\]\]", line, re.IGNORECASE)
        if table_marker:
            if active:
                tables.append(active)
            active = {"table_id": _normalize_slot_id(table_marker.group(1)), "headers": [], "rows": []}
            continue
        if re.fullmatch(r"\[\[END_TABLE\]\]", line, re.IGNORECASE):
            if active:
                tables.append(active)
                active = None
            continue
        field_marker = re.fullmatch(r"\[\[FIELD:([^\.\]]+)\.([^\]]+)\]\]\s*(.*)", line, re.IGNORECASE)
        if field_marker:
            table_id = _normalize_slot_id(field_marker.group(1))
            field_id = _normalize_slot_id(field_marker.group(2))
            target = next((item for item in tables if item["table_id"] == table_id), None)
            if target is None:
                target = {"table_id": table_id, "headers": [field_id], "rows": [{}]}
                tables.append(target)
            if not target["rows"]:
                target["rows"].append({})
            target["rows"][-1][field_id] = _plain_word_text(field_marker.group(3))
            if field_id not in target["headers"]:
                target["headers"].append(field_id)
            continue
        if active and "|" in line:
            cells = _split_markdown_row(line)
            if cells and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                continue
            if not active["headers"]:
                active["headers"] = cells
            else:
                active["rows"].append(dict(zip(active["headers"], cells)))
    if active:
        tables.append(active)
    return tables


def _normalize_slot_id(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).lower())


def _orphan_table_as_paragraphs(table_id: str, lines: list[str]) -> list[str]:
    """Preserve an unplaceable generated table as readable body paragraphs."""
    rows: list[list[str]] = []
    prose: list[str] = []
    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if "|" in line:
            cells = _split_markdown_row(line)
            if cells and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                continue
            rows.append(cells)
        else:
            plain = _plain_word_text(line)
            if plain:
                prose.append(plain)
    converted = [f"表格內容：{table_id}"]
    if rows:
        headers = rows[0]
        for values in rows[1:]:
            pairs = [
                f"{headers[index] or f'欄位 {index + 1}'}：{value}"
                for index, value in enumerate(values)
                if value and index < len(headers)
            ]
            if pairs:
                converted.append("；".join(pairs))
        if len(rows) == 1:
            converted.append("；".join(value for value in headers if value))
    converted.extend(prose)
    return converted


def normalize_generated_table_contracts(
    content: str, allowed_tables: list[dict] | set[str] | tuple[str, ...]
) -> tuple[str, dict]:
    """Keep valid table contracts and preserve unknown ones as body content.

    Local models occasionally invent friendly table IDs even when the template
    contract provides exact permanent IDs. Unknown tables must not disappear: if
    no Word table exists for an ID, their rows are converted to normal paragraphs
    in the current section so the document remains complete and Word-safe.
    """
    if isinstance(allowed_tables, (set, tuple)):
        canonical = {_normalize_slot_id(value): str(value) for value in allowed_tables}
    else:
        canonical = {
            _normalize_slot_id(item.get("table_id", "")): str(item.get("table_id", ""))
            for item in allowed_tables
            if item.get("table_id")
        }
    lines = str(content).replace("\r\n", "\n").split("\n")
    output: list[str] = []
    converted: list[dict] = []
    converted_inline: list[dict] = []
    index = 0
    while index < len(lines):
        marker = re.fullmatch(r"\s*\[\[TABLE:([^\]]+)\]\]\s*", lines[index], re.IGNORECASE)
        if not marker:
            # Models sometimes add a useful Markdown table inside a section even
            # though that table was not part of the template contract.  It must
            # not be mapped into an unrelated Word table, but silently dropping
            # it is data loss. Convert the complete table into readable section
            # paragraphs so every header and value survives deterministically.
            current = lines[index].strip()
            next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
            next_cells = _split_markdown_row(next_line) if "|" in next_line else []
            is_separator = bool(next_cells) and all(
                re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in next_cells
            )
            if current.count("|") >= 2 and is_separator:
                body = [lines[index], lines[index + 1]]
                index += 2
                while index < len(lines):
                    candidate = lines[index].strip()
                    if candidate.count("|") < 2:
                        break
                    body.append(lines[index])
                    index += 1
                paragraphs = _orphan_table_as_paragraphs("inline_markdown_table", body)
                output.extend(paragraphs)
                converted_inline.append({"rows": max(0, len(body) - 2), "paragraphs": len(paragraphs)})
                continue
            output.append(lines[index])
            index += 1
            continue
        requested_id = marker.group(1).strip()
        normalized = _normalize_slot_id(requested_id)
        body: list[str] = []
        index += 1
        while index < len(lines):
            if re.fullmatch(r"\s*\[\[END_TABLE\]\]\s*", lines[index], re.IGNORECASE):
                index += 1
                break
            if re.fullmatch(r"\s*\[\[(?:TABLE|SECTION):[^\]]+\]\].*", lines[index], re.IGNORECASE):
                break
            body.append(lines[index])
            index += 1
        if normalized in canonical:
            output.extend([f"[[TABLE:{canonical[normalized]}]]", *body, "[[END_TABLE]]"])
            continue
        paragraphs = _orphan_table_as_paragraphs(requested_id, body)
        output.extend(paragraphs)
        converted.append({
            "table_id": requested_id,
            "reason": "template_has_no_matching_table",
            "paragraphs": len(paragraphs),
        })
    return "\n".join(output), {
        "allowed_table_ids": list(canonical.values()),
        "converted_unknown_tables": converted,
        "converted_count": len(converted),
        "converted_inline_tables": converted_inline,
        "converted_inline_count": len(converted_inline),
    }


_FIELD_ALIASES = {
    "需求編號": "requirement_id", "需求代號": "requirement_id", "編號": "requirement_id",
    "需求項次": "requirement_id", "模組": "module", "功能模組": "module", "類別": "module",
    "需求說明": "description", "需求內容": "description", "說明": "description",
    "功能代號": "function_id", "功能編號": "function_id", "功能代碼": "function_id",
    "功能名稱": "function_name", "名稱": "function_name", "備註": "notes",
    "需求項目": "requirement", "優先順序": "priority", "優先級": "priority",
    "權限": "permission", "輸入": "input", "輸出": "output", "來源": "source",
    "資料類別": "data_category", "來源系統": "source_system",
    "預估初始筆數": "initial_volume", "預估年成長率": "annual_growth",
}


def _semantic_field_id(value: str, index: int = 0) -> str:
    normalized = _normalize_slot_id(value)
    canonical_ids = set(_FIELD_ALIASES.values())
    canonical_match = next(
        (field_id for field_id in canonical_ids if _normalize_slot_id(field_id) == normalized),
        None,
    )
    if canonical_match:
        return canonical_match
    for label, field_id in sorted(_FIELD_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if _normalize_slot_id(label) == normalized:
            return field_id
    return normalized or f"column_{index + 1}"


def _xml_text(element: ET._Element) -> str:
    return "".join(node.text or "" for node in element.iter(f"{{{WORD_NS}}}t")).strip()


def _table_rows(table: ET._Element) -> list[list[ET._Element]]:
    return [row.findall(f"{{{WORD_NS}}}tc") for row in table.findall(f"{{{WORD_NS}}}tr")]


def _table_caption_id(table: ET._Element) -> str:
    caption = table.find(f"{{{WORD_NS}}}tblPr/{{{WORD_NS}}}tblCaption")
    value = "" if caption is None else caption.get(f"{{{WORD_NS}}}val", "")
    return _normalize_slot_id(value.removeprefix("BDBU_TABLE:")) if value.startswith("BDBU_TABLE:") else ""


def _table_schema(table: ET._Element, section_id: str, table_index: int) -> dict:
    rows = _table_rows(table)
    header_cells = rows[0] if rows else []
    headers = [_xml_text(cell) for cell in header_cells]
    signature = "|".join(_normalize_slot_id(item) for item in headers)
    stable = _table_caption_id(table)
    if not stable:
        digest = hashlib.sha256(f"{section_id}|{table_index}|{signature}".encode("utf-8")).hexdigest()[:8]
        stable = f"table_{section_id or 'document'}_{table_index + 1}_{digest}"
    is_decorative = len(rows) == 1 and len(header_cells) == 1
    is_form = not is_decorative and bool(rows) and (
        any(not item for item in headers)
        or any(len(row) != len(header_cells) for row in rows[1:])
    )
    fields = []
    if is_decorative:
        fields = []
    elif is_form:
        for row_index, row in enumerate(rows):
            for cell_index in range(0, len(row) - 1, 2):
                label = _xml_text(row[cell_index]).strip().rstrip(":：")
                if not label:
                    continue
                field_id = _semantic_field_id(label, len(fields))
                fields.append({
                    "field_id": field_id,
                    "title": label,
                    "row": row_index,
                    "column": cell_index + 1,
                    "label_column": cell_index,
                    "permanent_id": "F" + hashlib.sha256(
                        f"{stable}|{row_index}|{cell_index}".encode()
                    ).hexdigest()[:12].upper(),
                })
    else:
        fields = [
            {
                "field_id": _semantic_field_id(header, index),
                "title": header or f"欄位 {index + 1}",
                "column": index,
                "label_column": index,
                "permanent_id": "F" + hashlib.sha256(f"{stable}|{index}".encode()).hexdigest()[:12].upper(),
            }
            for index, header in enumerate(headers)
        ]
    if is_decorative:
        required = False
    elif is_form:
        required = any(
            int(field.get("row", 0)) < len(rows)
            and int(field.get("column", 0)) < len(rows[int(field.get("row", 0))])
            and not _xml_text(rows[int(field.get("row", 0))][int(field.get("column", 0))])
            for field in fields
        )
    else:
        required = len(rows) <= 1 or any(not _xml_text(cell) for row in rows[1:] for cell in row)
    return {
        "table_id": stable,
        "section_id": section_id,
        "title": " / ".join(item for item in headers if item)[:160] or f"表格 {table_index + 1}",
        "headers": headers,
        "fields": fields,
        "layout": "decorative" if is_decorative else ("form" if is_form else "records"),
        "required": required,
        "rows": max(0, len(rows) - 1),
        "permanent_id": "T" + hashlib.sha256(stable.encode()).hexdigest()[:12].upper(),
    }


def extract_docx_template_schema(data: bytes) -> dict:
    """Inventory sections, tables, fields and stable IDs without changing a template."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    body = root.find(f"{{{WORD_NS}}}body")
    compiled = _compiled_paragraph_locators(root, style_names)
    sections: list[dict] = []
    tables: list[dict] = []
    current_section = "document"
    table_index = 0
    if body is not None:
        ordered_elements: list[ET._Element] = []
        for child in body:
            if child.tag == f"{{{WORD_NS}}}sdt":
                ordered_elements.extend(
                    item for item in child.iter()
                    if item.tag in {f"{{{WORD_NS}}}p", f"{{{WORD_NS}}}tbl"}
                    and not any(
                        ancestor.tag in {f"{{{WORD_NS}}}p", f"{{{WORD_NS}}}tbl"}
                        for ancestor in item.iterancestors()
                        if ancestor is not child
                    )
                )
            else:
                ordered_elements.append(child)
        for child in ordered_elements:
            if child.tag == f"{{{WORD_NS}}}p":
                text = _xml_text(child)
                style = child.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
                style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
                if text and _is_heading_style(style_id, style_names):
                    record = compiled.get(_paragraph_xml_path(child), {})
                    section_id = record.get("section_id") or _normalize_slot_id(text)
                    source = record.get("source") or "heading"
                    current_section = section_id
                    sections.append({
                        "section_id": current_section,
                        "base_section_id": record.get("base_section_id", current_section),
                        "title": text,
                        "source": source,
                        "permanent_id": record.get("permanent_id") or (
                            "S" + hashlib.sha256(current_section.encode()).hexdigest()[:12].upper()
                        ),
                        "xml_path": record.get("path", _paragraph_xml_path(child)),
                        "collision_resolved": bool(record.get("collision_resolved")),
                        "tables": [],
                    })
            elif child.tag == f"{{{WORD_NS}}}tbl":
                schema = _table_schema(child, current_section, table_index)
                tables.append(schema)
                matching = next((item for item in reversed(sections) if item["section_id"] == current_section), None)
                if matching is not None:
                    matching["tables"].append(schema)
                table_index += 1
    collisions: dict[str, list[str]] = {}
    for section in sections:
        if section.get("collision_resolved"):
            collisions.setdefault(section["base_section_id"], []).append(section["section_id"])
    return {
        "version": 2,
        "sections": sections,
        "tables": tables,
        "resolved_section_collisions": collisions,
    }


def preflight_docx_template(data: bytes, name: str = "template.docx") -> dict:
    """Compile a DOCX compatibility report before any model generation."""
    try:
        package = validate_docx_package(data)
        schema = extract_docx_template_schema(data)
        sections = extract_docx_section_map(data)
    except Exception as exc:
        return {
            "status": "invalid",
            "compatible": False,
            "name": name,
            "hard_errors": [str(exc)],
            "warnings": [],
            "sections": 0,
            "tables": 0,
        }
    section_ids = [item.get("section_id", "") for item in schema.get("sections", [])]
    duplicates = sorted({item for item in section_ids if item and section_ids.count(item) > 1})
    resolved_collisions = schema.get("resolved_section_collisions", {})
    warnings = []
    if not sections:
        warnings.append("範本沒有可辨識的標題、書籤或內容控制項；內容將只能保留於文件末端")
    if duplicates:
        warnings.append("範本包含重複章節 ID：" + "、".join(duplicates))
    if resolved_collisions:
        warnings.append(
            "已將同名章節編譯為永久唯一 ID：" + "、".join(sorted(resolved_collisions))
        )
    return {
        "status": "warning" if warnings else "compatible",
        "compatible": True,
        "name": name,
        "hard_errors": [],
        "warnings": warnings,
        "package": package,
        "sections": len(sections),
        "tables": len(schema.get("tables", [])),
        "fields": sum(len(item.get("fields", [])) for item in schema.get("tables", [])),
        "duplicate_section_ids": duplicates,
        "resolved_section_collisions": resolved_collisions,
        "schema_version": schema.get("version", 1),
    }


def _ensure_template_ids(root: ET._Element, schema: dict) -> dict:
    """Embed Word-native persistent section controls, table captions and paragraph IDs."""
    changed = 0
    body = root.find(f"{{{WORD_NS}}}body")
    if body is None:
        return {"sections": 0, "tables": 0, "fields": 0}
    paragraphs_by_path = {
        _paragraph_xml_path(paragraph): paragraph
        for paragraph in root.iter(f"{{{WORD_NS}}}p")
    }
    for section in schema.get("sections", []):
        paragraph = paragraphs_by_path.get(section.get("xml_path", ""))
        if paragraph is None:
            continue
        permanent_id = str(section.get("permanent_id", ""))
        desired_para_id = (permanent_id[-8:] if permanent_id else uuid.uuid4().hex[:8]).upper()
        if paragraph.get(f"{{{WORD_2010_NS}}}paraId") != desired_para_id:
            paragraph.set(f"{{{WORD_2010_NS}}}paraId", desired_para_id)
            changed += 1
        normalized_section = _normalize_slot_id(section["section_id"])
        if len(normalized_section) > 30:
            normalized_section = normalized_section[:20] + hashlib.sha256(
                normalized_section.encode("utf-8")
            ).hexdigest()[:8]
        bookmark_name = f"BDBU_S_{normalized_section}"
        existing_bookmark = next(
            (
                item for item in paragraph.findall(f".//{{{WORD_NS}}}bookmarkStart")
                if item.get(f"{{{WORD_NS}}}name", "").startswith("BDBU_S_")
            ),
            None,
        )
        if existing_bookmark is None:
            numeric_id = str(int(hashlib.sha256(bookmark_name.encode()).hexdigest()[:7], 16))
            start = ET.Element(f"{{{WORD_NS}}}bookmarkStart")
            start.set(f"{{{WORD_NS}}}id", numeric_id)
            start.set(f"{{{WORD_NS}}}name", bookmark_name)
            end = ET.Element(f"{{{WORD_NS}}}bookmarkEnd")
            end.set(f"{{{WORD_NS}}}id", numeric_id)
            paragraph.insert(0, start)
            paragraph.append(end)
            changed += 1
    tables = body.findall(f"{{{WORD_NS}}}tbl")
    for table, table_schema in zip(tables, schema.get("tables", [])):
        properties = table.find(f"{{{WORD_NS}}}tblPr")
        if properties is None:
            properties = ET.Element(f"{{{WORD_NS}}}tblPr")
            table.insert(0, properties)
        caption = properties.find(f"{{{WORD_NS}}}tblCaption")
        if caption is None:
            caption = ET.SubElement(properties, f"{{{WORD_NS}}}tblCaption")
        value = f"BDBU_TABLE:{table_schema['table_id']}"
        if caption.get(f"{{{WORD_NS}}}val") != value:
            caption.set(f"{{{WORD_NS}}}val", value)
            changed += 1
        rows = _table_rows(table)
        for field in table_schema.get("fields", []):
            row_index = int(field.get("row", 0))
            column = int(field.get("label_column", field.get("column", 0)))
            cell = rows[row_index][column] if row_index < len(rows) and column < len(rows[row_index]) else None
            if cell is None:
                continue
            paragraph = cell.find(f"{{{WORD_NS}}}p")
            if paragraph is not None and paragraph.get(f"{{{WORD_2010_NS}}}paraId") != field["permanent_id"][-8:]:
                paragraph.set(f"{{{WORD_2010_NS}}}paraId", field["permanent_id"][-8:])
                changed += 1
    return {
        "sections": len(schema.get("sections", [])),
        "tables": len(schema.get("tables", [])),
        "fields": sum(len(item.get("fields", [])) for item in schema.get("tables", [])),
        "changed_nodes": changed,
    }


def _enable_update_fields(payload: bytes) -> bytes:
    root = ET.fromstring(payload)
    update = root.find(f"{{{WORD_NS}}}updateFields")
    if update is None:
        update = ET.SubElement(root, f"{{{WORD_NS}}}updateFields")
    update.set(f"{{{WORD_NS}}}val", "true")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _docx_style_names(archive: zipfile.ZipFile) -> dict[str, str]:
    """Resolve Word's internal style IDs to their human-readable names.

    Localized Word documents commonly store Heading 1/2 as numeric IDs such as
    ``1`` and ``2``.  Looking only at ``w:pStyle/@w:val`` therefore misses real
    headings even though Word and python-docx display them correctly.
    """
    if "word/styles.xml" not in archive.namelist():
        return {}
    root = ET.fromstring(archive.read("word/styles.xml"))
    names: dict[str, str] = {}
    for style in root.iter(f"{{{WORD_NS}}}style"):
        style_id = style.get(f"{{{WORD_NS}}}styleId", "")
        name = style.find(f"{{{WORD_NS}}}name")
        aliases = style.find(f"{{{WORD_NS}}}aliases")
        labels = [style_id]
        if name is not None:
            labels.append(name.get(f"{{{WORD_NS}}}val", ""))
        if aliases is not None:
            labels.append(aliases.get(f"{{{WORD_NS}}}val", ""))
        if style_id:
            names[style_id] = " ".join(label for label in labels if label)
    return names


def _style_label(style_id: str, style_names: dict[str, str]) -> str:
    return f"{style_id} {style_names.get(style_id, '')}".strip().lower().replace(" ", "")


def _is_heading_style(style_id: str, style_names: dict[str, str]) -> bool:
    label = _style_label(style_id, style_names)
    return any(token in label for token in ("heading", "title", "標題"))


def _is_toc_style(style_id: str, style_names: dict[str, str]) -> bool:
    label = _style_label(style_id, style_names)
    return "toc" in label or "tableofcontents" in label or "目錄" in label


def _heading_aliases(value: str) -> set[str]:
    """Return conservative aliases for an exact chapter-title match.

    The only tolerated difference is a leading chapter number.  Fuzzy/semantic
    matching is intentionally excluded because a wrong match can corrupt a
    template section.
    """
    text = str(value).strip()
    aliases = {_normalize_slot_id(text)}
    without_number = re.sub(
        r"^\s*(?:第\s*[0-9一二三四五六七八九十百千]+\s*[章節篇部]\s*|"
        r"[0-9]+(?:\s*[.．]\s*[0-9]+)*(?:\s*[.．、):：-])?\s*)",
        "",
        text,
    )
    aliases.add(_normalize_slot_id(without_number))
    return {alias for alias in aliases if alias}


def _paragraph_stable_locator(paragraph: ET._Element, text: str, is_heading: bool) -> tuple[str, str]:
    current = paragraph
    while current is not None:
        if current.tag == f"{{{WORD_NS}}}sdt":
            tag = current.find(f"{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}tag")
            alias = current.find(f"{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}alias")
            marker = tag if tag is not None else alias
            if marker is not None and marker.get(f"{{{WORD_NS}}}val"):
                value = marker.get(f"{{{WORD_NS}}}val", "")
                if value.startswith("BDBU_SECTION:"):
                    return value.removeprefix("BDBU_SECTION:"), "content_control"
                return _normalize_slot_id(value), "content_control"
        current = current.getparent()
    bookmark = paragraph.find(f".//{{{WORD_NS}}}bookmarkStart")
    if bookmark is not None:
        name = bookmark.get(f"{{{WORD_NS}}}name", "")
        if name and not name.startswith("_"):
            if name.startswith("BDBU_S_"):
                return name.removeprefix("BDBU_S_"), "bookmark"
            return _normalize_slot_id(name), "bookmark"
    return (_normalize_slot_id(text), "heading") if is_heading else ("", "")


def _paragraph_stable_id(paragraph: ET._Element, text: str, is_heading: bool) -> str:
    return _paragraph_stable_locator(paragraph, text, is_heading)[0]


def _paragraph_xml_path(paragraph: ET._Element) -> str:
    return paragraph.getroottree().getpath(paragraph)


def _compiled_paragraph_locators(root: ET._Element, style_names: dict[str, str]) -> dict[str, dict]:
    """Compile collision-safe, deterministic locators for writable body paragraphs."""
    records: list[dict] = []
    for paragraph in root.iter(f"{{{WORD_NS}}}p"):
        if any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in paragraph.iterancestors()):
            continue
        nodes = [node for node in paragraph.iter(f"{{{WORD_NS}}}t") if node.text]
        if not nodes:
            continue
        text = "".join(node.text or "" for node in nodes).strip()
        style = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
        style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
        is_heading = _is_heading_style(style_id, style_names)
        base_id, locator_type = _paragraph_stable_locator(paragraph, text, is_heading)
        if not base_id:
            continue
        records.append({
            "path": _paragraph_xml_path(paragraph),
            "base_section_id": base_id,
            "title": text,
            "source": locator_type or "heading",
            "is_heading": is_heading,
        })

    counts: dict[str, int] = {}
    for record in records:
        base_id = record["base_section_id"]
        counts[base_id] = counts.get(base_id, 0) + 1
    for record in records:
        base_id = record["base_section_id"]
        if counts[base_id] > 1:
            digest = hashlib.sha256(
                f"word/document.xml\0{record['path']}\0{base_id}".encode("utf-8")
            ).hexdigest()[:8].upper()
            record["section_id"] = f"{base_id}--{digest}"
            record["collision_resolved"] = True
        else:
            record["section_id"] = base_id
            record["collision_resolved"] = False
        record["permanent_id"] = "S" + hashlib.sha256(
            f"word/document.xml\0{record['path']}".encode("utf-8")
        ).hexdigest()[:12].upper()
    return {record["path"]: record for record in records}


def extract_docx_section_map(data: bytes, max_sections: int = 250) -> list[dict]:
    """Return stable template anchors for chapter-aware generation.

    Content-control tags/aliases and bookmarks take priority. Heading text is a
    deterministic fallback so old templates work without being redesigned.
    """
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        if "word/document.xml" not in archive.namelist():
            return []
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    compiled = _compiled_paragraph_locators(root, style_names)
    sections = [
        {
            "section_id": record["section_id"],
            "base_section_id": record["base_section_id"],
            "title": record["title"],
            "source": record["source"],
            "permanent_id": record["permanent_id"],
            "xml_path": record["path"],
            "collision_resolved": record["collision_resolved"],
        }
        for record in compiled.values()
    ][:max_sections]
    schema = extract_docx_template_schema(data)
    tables_by_section: dict[str, list[dict]] = {}
    for table in schema.get("tables", []):
        tables_by_section.setdefault(table.get("section_id", "document"), []).append(table)
    for section in sections:
        section["tables"] = tables_by_section.get(section["section_id"], [])
    return sections


def extract_docx_position_map(data: bytes) -> dict:
    """Extract text by compiled section and table locator for placement QA."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    body = root.find(f"{{{WORD_NS}}}body")
    if body is None:
        return {"sections": {}, "tables": {}}
    compiled = _compiled_paragraph_locators(root, style_names)
    sections: dict[str, list[str]] = {"document": []}
    current_section = "document"
    for element in body.iter():
        if element.tag == f"{{{WORD_NS}}}p":
            if any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in element.iterancestors()):
                continue
            text = _xml_text(element).strip()
            if not text:
                continue
            record = compiled.get(_paragraph_xml_path(element))
            if record and record.get("is_heading"):
                current_section = record["section_id"]
            sections.setdefault(current_section, []).append(text)

    schema = extract_docx_template_schema(data)
    table_elements = body.findall(f"{{{WORD_NS}}}tbl")
    tables: dict[str, str] = {}
    for table, contract in zip(table_elements, schema.get("tables", [])):
        tables[contract["table_id"]] = "\n".join(
            text for text in (_xml_text(cell).strip() for cell in table.iter(f"{{{WORD_NS}}}tc")) if text
        )
        section_id = contract.get("section_id", "document")
        if tables[contract["table_id"]]:
            sections.setdefault(section_id, []).append(tables[contract["table_id"]])
    return {
        "sections": {key: "\n".join(values) for key, values in sections.items()},
        "tables": tables,
    }


def _set_word_text(nodes: list[ET.Element], value: str) -> int:
    original = "".join(node.text or "" for node in nodes)
    if original == value:
        return 0
    if not nodes:
        return 0

    # Preserve every existing run and distribute replacement text according
    # to the original run lengths.  This retains mixed fonts, emphasis,
    # colours and hyperlink containers instead of collapsing the paragraph
    # into the first run.
    weights = [max(1, len(node.text or "")) for node in nodes]
    total_weight = sum(weights)
    cursor = 0
    cumulative = 0
    for index, (node, weight) in enumerate(zip(nodes, weights)):
        cumulative += weight
        end = len(value) if index == len(nodes) - 1 else round(len(value) * cumulative / total_weight)
        replacement = value[cursor:end]
        node.text = replacement
        if replacement[:1].isspace() or replacement[-1:].isspace():
            node.set(XML_SPACE, "preserve")
        else:
            node.attrib.pop(XML_SPACE, None)
        _remove_instruction_blue(node.getparent())
        cursor = end
    return 1


def _remove_instruction_blue(run: ET._Element | None) -> None:
    if run is None or run.tag != f"{{{WORD_NS}}}r":
        return
    run_properties = run.find(f"{{{WORD_NS}}}rPr")
    if run_properties is None:
        return
    color = run_properties.find(f"{{{WORD_NS}}}color")
    if color is None:
        return
    value = color.get(f"{{{WORD_NS}}}val", "").lower()
    if value in {"0000ff", "0000fe", "0563c1"}:
        run_properties.remove(color)


def _direct_font_points(paragraph: ET._Element) -> float:
    values: list[float] = []
    for size in paragraph.findall(f".//{{{WORD_NS}}}rPr/{{{WORD_NS}}}sz"):
        try:
            values.append(int(size.get(f"{{{WORD_NS}}}val", "0")) / 2)
        except ValueError:
            continue
    return max(values or [0.0])


def _body_prototype_is_safe(paragraph: ET._Element) -> bool:
    text = _xml_text(paragraph)
    properties = paragraph.find(f"{{{WORD_NS}}}pPr")
    alignment = None if properties is None else properties.find(f"{{{WORD_NS}}}jc")
    alignment_value = "" if alignment is None else alignment.get(f"{{{WORD_NS}}}val", "")
    return (
        _direct_font_points(paragraph) <= 14
        and not (len(text) >= 40 and alignment_value in {"center", "right"})
        and "內容產製未完成" not in text
    )


def _sanitize_cloned_paragraph_properties(properties: ET._Element, kind: str) -> None:
    for section_properties in properties.findall(f"{{{WORD_NS}}}sectPr"):
        properties.remove(section_properties)
    if kind != "body":
        return
    for tag in ("jc", "pageBreakBefore", "keepNext", "keepLines"):
        element = properties.find(f"{{{WORD_NS}}}{tag}")
        if element is not None:
            if tag != "jc" or element.get(f"{{{WORD_NS}}}val", "") in {"center", "right"}:
                properties.remove(element)


def _sanitize_cloned_run_properties(properties: ET._Element, kind: str) -> None:
    if kind != "body":
        return
    for tag in ("b", "bCs", "i", "iCs", "caps", "smallCaps", "vertAlign"):
        element = properties.find(f"{{{WORD_NS}}}{tag}")
        if element is not None:
            properties.remove(element)
    for tag in ("sz", "szCs"):
        element = properties.find(f"{{{WORD_NS}}}{tag}")
        if element is None:
            continue
        try:
            if int(element.get(f"{{{WORD_NS}}}val", "0")) > 28:
                properties.remove(element)
        except ValueError:
            properties.remove(element)


def _new_word_paragraph_like(prototype: ET._Element, value: str, *, kind: str = "body") -> ET._Element:
    """Create a text-only paragraph while preserving the template's local style.

    Drawings, fields, bookmarks and section breaks are deliberately not cloned.
    Only paragraph properties and the first text run's run properties are reused.
    """
    paragraph = ET.Element(f"{{{WORD_NS}}}p")
    paragraph_properties = prototype.find(f"{{{WORD_NS}}}pPr")
    if paragraph_properties is not None:
        copied_properties = deepcopy(paragraph_properties)
        _sanitize_cloned_paragraph_properties(copied_properties, kind)
        paragraph.append(copied_properties)
    run = ET.SubElement(paragraph, f"{{{WORD_NS}}}r")
    prototype_run = next(iter(prototype.iter(f"{{{WORD_NS}}}r")), None)
    if prototype_run is not None:
        run_properties = prototype_run.find(f"{{{WORD_NS}}}rPr")
        if run_properties is not None:
            copied_run_properties = deepcopy(run_properties)
            _sanitize_cloned_run_properties(copied_run_properties, kind)
            run.append(copied_run_properties)
    _remove_instruction_blue(run)
    text_node = ET.SubElement(run, f"{{{WORD_NS}}}t")
    text_node.text = value
    if value[:1].isspace() or value[-1:].isspace():
        text_node.set(XML_SPACE, "preserve")
    return paragraph


def _set_cell_text(cell: ET._Element, value: str) -> int:
    paragraphs = cell.findall(f"{{{WORD_NS}}}p")
    if not paragraphs:
        paragraphs = [ET.SubElement(cell, f"{{{WORD_NS}}}p")]
    lines = value.replace("\r\n", "\n").split("\n") or [""]
    while len(paragraphs) < len(lines):
        clone = _new_word_paragraph_like(paragraphs[-1], "")
        paragraphs[-1].addnext(clone)
        paragraphs.append(clone)
    changed = 0
    for paragraph, line in zip(paragraphs, lines):
        nodes = [node for node in paragraph.iter(f"{{{WORD_NS}}}t")]
        if nodes:
            changed += _set_word_text(nodes, line)
        else:
            run = ET.SubElement(paragraph, f"{{{WORD_NS}}}r")
            text = ET.SubElement(run, f"{{{WORD_NS}}}t")
            text.text = line
            changed += 1
    return changed


def _clone_ooxml_state(root: ET._Element) -> dict[str, int]:
    numeric_values = []
    for xpath, attribute in (
        (f".//{{{WORD_NS}}}bookmarkStart", f"{{{WORD_NS}}}id"),
        (f".//{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}id", f"{{{WORD_NS}}}val"),
        (".//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr", "id"),
        (".//{http://schemas.openxmlformats.org/drawingml/2006/picture}cNvPr", "id"),
    ):
        for element in root.findall(xpath):
            try:
                numeric_values.append(int(element.get(attribute, "0")))
            except ValueError:
                continue
    return {"next_numeric": max(numeric_values or [0]) + 1}


def _reassign_cloned_ooxml_ids(clone: ET._Element, state: dict[str, int]) -> None:
    """Prevent duplicate Word IDs when a template table is repeated."""
    bookmark_ids: dict[str, str] = {}
    for start in clone.findall(f".//{{{WORD_NS}}}bookmarkStart"):
        old = start.get(f"{{{WORD_NS}}}id", "")
        new = str(state["next_numeric"])
        state["next_numeric"] += 1
        start.set(f"{{{WORD_NS}}}id", new)
        bookmark_ids[old] = new
        name = start.get(f"{{{WORD_NS}}}name")
        if name and not name.startswith("_"):
            start.set(f"{{{WORD_NS}}}name", f"{name}_{new}")
    for end in clone.findall(f".//{{{WORD_NS}}}bookmarkEnd"):
        old = end.get(f"{{{WORD_NS}}}id", "")
        if old in bookmark_ids:
            end.set(f"{{{WORD_NS}}}id", bookmark_ids[old])

    for element, attribute in [
        *[(item, f"{{{WORD_NS}}}val") for item in clone.findall(f".//{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}id")],
        *[(item, "id") for item in clone.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr")],
        *[(item, "id") for item in clone.findall(".//{http://schemas.openxmlformats.org/drawingml/2006/picture}cNvPr")],
    ]:
        element.set(attribute, str(state["next_numeric"]))
        state["next_numeric"] += 1

    for paragraph in clone.findall(f".//{{{WORD_NS}}}p"):
        if paragraph.get(f"{{{WORD_2010_NS}}}paraId") is not None:
            paragraph.set(f"{{{WORD_2010_NS}}}paraId", uuid.uuid4().hex[:8].upper())
        if paragraph.get(f"{{{WORD_2010_NS}}}textId") is not None:
            paragraph.set(f"{{{WORD_2010_NS}}}textId", uuid.uuid4().hex[:8].upper())


def _resolve_table_schema(requested_id: str, schemas: list[dict]) -> dict | None:
    normalized = _normalize_slot_id(requested_id)
    exact = [item for item in schemas if _normalize_slot_id(item["table_id"]) == normalized]
    if len(exact) == 1:
        return exact[0]
    section_matches = [item for item in schemas if _normalize_slot_id(item.get("section_id", "")) == normalized]
    return section_matches[0] if len(section_matches) == 1 else None


def _table_content_signature(table: ET._Element) -> str:
    values = [normalize_document_text(_xml_text(cell)) for row in _table_rows(table) for cell in row]
    return hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()


def _usable_page_width(root: ET._Element) -> int:
    section = next(reversed(root.findall(f".//{{{WORD_NS}}}sectPr")), None)
    if section is None:
        return 9360
    size = section.find(f"{{{WORD_NS}}}pgSz")
    margins = section.find(f"{{{WORD_NS}}}pgMar")
    try:
        width = int(size.get(f"{{{WORD_NS}}}w", "12240")) if size is not None else 12240
        left = int(margins.get(f"{{{WORD_NS}}}left", "1440")) if margins is not None else 1440
        right = int(margins.get(f"{{{WORD_NS}}}right", "1440")) if margins is not None else 1440
        return max(1440, width - left - right)
    except ValueError:
        return 9360


def _normalize_table_geometry(table: ET._Element, usable_width: int) -> dict:
    grid_columns = table.findall(f"{{{WORD_NS}}}tblGrid/{{{WORD_NS}}}gridCol")
    widths: list[int] = []
    for column in grid_columns:
        try:
            widths.append(int(column.get(f"{{{WORD_NS}}}w", "0")))
        except ValueError:
            widths.append(0)
    total = sum(widths)
    if not widths or total <= usable_width or total <= 0:
        return {"changed": False, "before_width": total, "after_width": total, "usable_width": usable_width}
    scaled = [max(240, round(value * usable_width / total)) for value in widths]
    scaled[-1] += usable_width - sum(scaled)
    for column, value in zip(grid_columns, scaled):
        column.set(f"{{{WORD_NS}}}w", str(value))
    for row in _table_rows(table):
        column_index = 0
        for cell in row:
            grid_span = cell.find(f"{{{WORD_NS}}}tcPr/{{{WORD_NS}}}gridSpan")
            try:
                span = max(1, int(grid_span.get(f"{{{WORD_NS}}}val", "1"))) if grid_span is not None else 1
            except ValueError:
                span = 1
            cell_width = sum(scaled[column_index:column_index + span])
            properties = cell.find(f"{{{WORD_NS}}}tcPr")
            if properties is None:
                properties = ET.Element(f"{{{WORD_NS}}}tcPr")
                cell.insert(0, properties)
            width = properties.find(f"{{{WORD_NS}}}tcW")
            if width is None:
                width = ET.SubElement(properties, f"{{{WORD_NS}}}tcW")
            width.set(f"{{{WORD_NS}}}type", "dxa")
            width.set(f"{{{WORD_NS}}}w", str(cell_width))
            column_index += span
    properties = table.find(f"{{{WORD_NS}}}tblPr")
    if properties is None:
        properties = ET.Element(f"{{{WORD_NS}}}tblPr")
        table.insert(0, properties)
    table_width = properties.find(f"{{{WORD_NS}}}tblW")
    if table_width is None:
        table_width = ET.SubElement(properties, f"{{{WORD_NS}}}tblW")
    table_width.set(f"{{{WORD_NS}}}type", "dxa")
    table_width.set(f"{{{WORD_NS}}}w", str(usable_width))
    layout = properties.find(f"{{{WORD_NS}}}tblLayout")
    if layout is None:
        layout = ET.SubElement(properties, f"{{{WORD_NS}}}tblLayout")
    layout.set(f"{{{WORD_NS}}}type", "fixed")
    return {"changed": True, "before_width": total, "after_width": usable_width, "usable_width": usable_width}


def _apply_generated_tables(
    root: ET._Element,
    schema: dict,
    generated_tables: list[dict],
    document_strategy: str,
) -> dict:
    body = root.find(f"{{{WORD_NS}}}body")
    elements = [] if body is None else body.findall(f"{{{WORD_NS}}}tbl")
    schemas = schema.get("tables", [])
    clone_state = _clone_ooxml_state(root)
    audit = {
        "requested_tables": len(generated_tables), "matched_tables": 0,
        "written_rows": 0, "inserted_rows": 0, "written_cells": 0,
        "inserted_tables": 0,
        "unmatched_tables": [], "unmatched_fields": [], "strategy_omitted_rows": 0,
        "blank_requested_tables": [], "unchanged_requested_tables": [],
        "changed_tables": [], "written_nonempty_cells": 0, "geometry": [],
    }
    usable_width = _usable_page_width(root)
    for generated in generated_tables:
        requested_table_id = generated.get("table_id", "")
        target = _resolve_table_schema(requested_table_id, schemas)
        if target is None:
            audit["unmatched_tables"].append(requested_table_id)
            continue
        incoming_rows_all = list(generated.get("rows", []))
        if not any(
            normalize_document_text(value)
            for incoming in incoming_rows_all
            for value in incoming.values()
        ):
            audit["blank_requested_tables"].append(target["table_id"])
            continue
        table_index = schemas.index(target)
        if table_index >= len(elements):
            audit["unmatched_tables"].append(generated.get("table_id", ""))
            continue
        table = elements[table_index]
        before_signature = _table_content_signature(table)
        row_elements = table.findall(f"{{{WORD_NS}}}tr")
        rows = _table_rows(table)
        if not rows:
            audit["unmatched_tables"].append(generated.get("table_id", ""))
            continue
        fields = target.get("fields", [])
        if target.get("layout") == "form":
            incoming_rows = list(generated.get("rows", []))
            if document_strategy != "完整內容優先" and len(incoming_rows) > 1:
                audit["strategy_omitted_rows"] += len(incoming_rows) - 1
                incoming_rows = incoming_rows[:1]
            field_targets = {
                item["field_id"]: item for item in fields
            }
            normalized_targets = {
                _normalize_slot_id(item["field_id"]): item for item in fields
            }
            title_targets = {
                _normalize_slot_id(item["title"]): item for item in fields
            }
            prototype = deepcopy(table)
            current_table = table
            for record_index, incoming in enumerate(incoming_rows):
                if record_index:
                    current_table = deepcopy(prototype)
                    _reassign_cloned_ooxml_ids(current_table, clone_state)
                    current_rows = _table_rows(current_table)
                    for field in fields:
                        row_index = int(field.get("row", 0))
                        column = int(field.get("column", 0))
                        if row_index < len(current_rows) and column < len(current_rows[row_index]):
                            _set_cell_text(current_rows[row_index][column], "")
                    table.addnext(current_table)
                    table = current_table
                    audit["inserted_tables"] += 1
                    audit["inserted_rows"] += 1
                current_rows = _table_rows(current_table)
                wrote_row = False
                for incoming_field, value in incoming.items():
                    cleaned_value = _plain_word_text(value)
                    if not cleaned_value:
                        continue
                    normalized = _normalize_slot_id(incoming_field)
                    semantic = _semantic_field_id(incoming_field)
                    field = field_targets.get(semantic) or normalized_targets.get(normalized) or title_targets.get(normalized)
                    if field is None:
                        audit["unmatched_fields"].append({"table_id": target["table_id"], "field": incoming_field})
                        continue
                    row_index = int(field.get("row", 0))
                    column = int(field.get("column", 0))
                    if row_index >= len(current_rows) or column >= len(current_rows[row_index]):
                        audit["unmatched_fields"].append({"table_id": target["table_id"], "field": incoming_field})
                        continue
                    audit["written_cells"] += _set_cell_text(current_rows[row_index][column], cleaned_value)
                    audit["written_nonempty_cells"] += 1
                    wrote_row = True
                if wrote_row:
                    audit["written_rows"] += 1
            audit["matched_tables"] += 1
            after_signature = _table_content_signature(table)
            if after_signature == before_signature:
                audit["unchanged_requested_tables"].append(target["table_id"])
            else:
                audit["changed_tables"].append(target["table_id"])
            audit["geometry"].append({"table_id": target["table_id"], **_normalize_table_geometry(table, usable_width)})
            continue
        field_columns = {item["field_id"]: item["column"] for item in fields}
        normalized_field_columns = {
            _normalize_slot_id(item["field_id"]): item["column"] for item in fields
        }
        title_columns = {_normalize_slot_id(item["title"]): item["column"] for item in fields}
        incoming_rows = list(generated.get("rows", []))
        data_row_elements = row_elements[1:]
        data_rows = rows[1:]
        if document_strategy == "摘要優先" and incoming_rows:
            incoming_rows = incoming_rows[:max(1, len(data_rows))]
        if document_strategy in {"版面優先", "嚴格版面"} and len(incoming_rows) > len(data_rows):
            audit["strategy_omitted_rows"] += len(incoming_rows) - len(data_rows)
            incoming_rows = incoming_rows[:len(data_rows)]
        while len(data_rows) < len(incoming_rows) and document_strategy == "完整內容優先":
            prototype = data_row_elements[-1] if data_row_elements else row_elements[-1]
            cloned = deepcopy(prototype)
            for cell in cloned.findall(f"{{{WORD_NS}}}tc"):
                _set_cell_text(cell, "")
            table.append(cloned)
            data_row_elements.append(cloned)
            data_rows.append(cloned.findall(f"{{{WORD_NS}}}tc"))
            audit["inserted_rows"] += 1
        for row_index, incoming in enumerate(incoming_rows):
            if row_index >= len(data_rows):
                break
            cells = data_rows[row_index]
            wrote_row = False
            for incoming_field, value in incoming.items():
                cleaned_value = _plain_word_text(value)
                if not cleaned_value:
                    continue
                normalized = _normalize_slot_id(incoming_field)
                semantic = _semantic_field_id(incoming_field)
                column = field_columns.get(semantic, normalized_field_columns.get(normalized, title_columns.get(normalized)))
                if column is None or column >= len(cells):
                    audit["unmatched_fields"].append({"table_id": target["table_id"], "field": incoming_field})
                    continue
                audit["written_cells"] += _set_cell_text(cells[column], cleaned_value)
                audit["written_nonempty_cells"] += 1
                wrote_row = True
            if wrote_row:
                audit["written_rows"] += 1
        audit["matched_tables"] += 1
        after_signature = _table_content_signature(table)
        if after_signature == before_signature:
            audit["unchanged_requested_tables"].append(target["table_id"])
        else:
            audit["changed_tables"].append(target["table_id"])
        audit["geometry"].append({"table_id": target["table_id"], **_normalize_table_geometry(table, usable_width)})
    audit["required_failures"] = sorted(set(
        audit["unmatched_tables"] + audit["blank_requested_tables"] + audit["unchanged_requested_tables"]
    ))
    return audit


def apply_generated_content_to_docx(
    data: bytes,
    content: str,
    document_strategy: str = "完整內容優先",
    *,
    structured_blocks: list[dict] | None = None,
    generated_tables: list[dict] | None = None,
) -> tuple[bytes, dict]:
    """Fill an existing DOCX locally without asking a model for replacement JSON.

    Existing paragraphs, tables, styles, headers, footers and section settings stay
    in the package. Generated blocks are written into the template's body text
    slots in document order. This is deliberately deterministic and fast.
    """
    structured_blocks = (
        list(structured_blocks) if structured_blocks is not None else _generated_structured_blocks(content)
    )
    generated_tables = (
        list(generated_tables) if generated_tables is not None else _generated_table_blocks(content)
    )
    if not structured_blocks and not generated_tables:
        raise ValueError("模型沒有產生可寫入 Word 的內容")
    if document_strategy not in {"完整內容優先", "版面優先", "摘要優先", "嚴格版面"}:
        raise ValueError(f"未知的文件產製策略：{document_strategy}")

    source = BytesIO(data)
    output = BytesIO()
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        if "word/document.xml" not in zin.namelist():
            raise ValueError("範本不是有效的 DOCX 文件")
        document_payload = zin.read("word/document.xml")
        root = ET.fromstring(document_payload)
        style_names = _docx_style_names(zin)
        compiled_locators = _compiled_paragraph_locators(root, style_names)
        template_schema = extract_docx_template_schema(data)
        permanent_ids = _ensure_template_ids(root, template_schema)
        table_audit = _apply_generated_tables(root, template_schema, generated_tables, document_strategy)
        paragraph_slots: list[dict] = []
        current_section = ""
        for paragraph in root.iter(f"{{{WORD_NS}}}p"):
            if any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in paragraph.iterancestors()):
                continue
            if any(node.tag in {f"{{{WORD_NS}}}instrText", f"{{{WORD_NS}}}fldChar"} for node in paragraph.iter()):
                continue
            nodes = [node for node in paragraph.iter(f"{{{WORD_NS}}}t") if node.text]
            if nodes:
                style = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
                style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
                if _is_toc_style(style_id, style_names):
                    continue
                is_heading = _is_heading_style(style_id, style_names)
                original_text = "".join(node.text or "" for node in nodes)
                record = compiled_locators.get(_paragraph_xml_path(paragraph), {})
                stable_id = record.get("section_id", "")
                locator_type = record.get("source", "")
                if is_heading and stable_id:
                    current_section = stable_id
                paragraph_slots.append({
                    "paragraph": paragraph,
                    "nodes": nodes,
                    "kind": "heading" if is_heading else "body",
                    "slot_id": stable_id,
                    "section_id": stable_id or current_section,
                    "locator_type": locator_type,
                    "permanent_id": record.get("permanent_id", ""),
                    "xml_path": record.get("path", _paragraph_xml_path(paragraph)),
                    "original_text": original_text,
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
        strategy_omitted_blocks = 0
        section_slots: dict[tuple[str, str], list[dict]] = {}
        for slot in paragraph_slots:
            section_id = slot.get("slot_id") if slot.get("locator_type") in {"content_control", "bookmark"} else slot.get("section_id")
            if not section_id:
                continue
            section_slots.setdefault((section_id, slot["kind"]), []).append(slot)

        # Repair omitted model markers only when an authored Markdown heading
        # matches exactly one template heading. This remains deterministic and
        # never falls back to sequential or fuzzy replacement.
        alias_targets: dict[str, set[str]] = {}
        for slot in paragraph_slots:
            if slot["kind"] != "heading" or not slot.get("section_id"):
                continue
            for alias in _heading_aliases(slot.get("original_text", "")):
                alias_targets.setdefault(alias, set()).add(slot["section_id"])
        unique_alias_targets = {
            alias: next(iter(targets)) for alias, targets in alias_targets.items() if len(targets) == 1
        }
        inferred_sections: dict[str, str] = {}
        for item in structured_blocks:
            if item["kind"] != "heading" or item.get("explicit_target"):
                continue
            targets = {
                unique_alias_targets[alias]
                for alias in _heading_aliases(item["text"])
                if alias in unique_alias_targets
            }
            if len(targets) == 1 and item.get("section_id"):
                inferred_sections[item["section_id"]] = next(iter(targets))
        inferred_block_count = 0
        for item in structured_blocks:
            if item.get("explicit_target") or item.get("section_id") not in inferred_sections:
                continue
            item["section_id"] = inferred_sections[item["section_id"]]
            item["explicit_target"] = True
            item["target_origin"] = "exact_heading_match"
            inferred_block_count += 1

        known_section_ids = {section_id for section_id, _kind in section_slots}
        inserted_by_kind = {"heading": 0, "body": 0}

        def nearest_prototype(anchor: ET._Element, kind: str) -> ET._Element:
            candidates = [slot for slot in paragraph_slots if slot["kind"] == kind]
            if kind == "body":
                safe_candidates = [
                    slot for slot in candidates if _body_prototype_is_safe(slot["paragraph"])
                ]
                if safe_candidates:
                    candidates = safe_candidates
            if not candidates and kind == "body":
                candidates = [slot for slot in paragraph_slots if slot["kind"] == "heading"]
            if not candidates:
                return anchor
            try:
                anchor_position = next(
                    index for index, slot in enumerate(paragraph_slots)
                    if slot["paragraph"] is anchor
                )
            except StopIteration:
                anchor_position = 0
            return min(
                candidates,
                key=lambda slot: abs(paragraph_slots.index(slot) - anchor_position),
            )["paragraph"]

        def insert_values_after(
            anchor: ET._Element, prototype: ET._Element, values: list[tuple[int, str]], kind: str
        ) -> None:
            nonlocal matched_stable_slots
            current_anchor = anchor
            for index, value in values:
                inserted = _new_word_paragraph_like(prototype, value, kind=kind)
                current_anchor.addnext(inserted)
                current_anchor = inserted
                consumed.add(index)
                inserted_by_kind[kind] += 1
                matched_stable_slots += 1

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
                    if values and section_id in known_section_ids and document_strategy == "完整內容優先":
                        heading_slots = section_slots.get((section_id, "heading"), [])
                        body_slots = section_slots.get((section_id, "body"), [])
                        anchor_slot = (body_slots or heading_slots)[-1]
                        insert_values_after(
                            anchor_slot["paragraph"],
                            nearest_prototype(anchor_slot["paragraph"], kind),
                            values,
                            kind,
                        )
                    elif values:
                        strategy_omitted_blocks += len(values)
                    continue
                for slot, (index, value) in zip(slots, values):
                    assignments[id(slot)] = value
                    consumed.add(index)
                    matched_stable_slots += 1
                overflow = max(0, len(values) - len(slots))
                overflow_by_kind[kind] += overflow
                if overflow:
                    remaining = values[len(slots):]
                    if document_strategy == "完整內容優先":
                        insert_values_after(
                            slots[-1]["paragraph"],
                            slots[-1]["paragraph"],
                            remaining,
                            kind,
                        )
                    elif document_strategy in {"版面優先", "摘要優先"}:
                        existing = assignments.get(id(slots[-1]), "")
                        merged = "；".join([existing, *(value for _index, value in remaining)]).strip("；")
                        if document_strategy == "摘要優先" and len(merged) > 320:
                            merged = merged[:317].rstrip() + "..."
                        assignments[id(slots[-1])] = merged
                        consumed.update(index for index, _value in remaining)
                        strategy_omitted_blocks += len(remaining)
                    else:
                        # Strict layout never grows or condenses a template
                        # slot.  Leave overflow unconsumed so placement QA can
                        # report it as a blocking fidelity issue.
                        strategy_omitted_blocks += len(remaining)

        unmatched = [
            (index, item) for index, item in enumerate(structured_blocks)
            if item.get("explicit_target") and index not in consumed
            and item.get("target_origin") != "exact_heading_match"
        ]
        # Preserve recoverable content by appending unmatched blocks with a
        # template-derived paragraph style. The audit still records that these
        # blocks could not be placed at their preferred locations.
        fallback_appended_blocks = 0
        if unmatched and document_strategy == "完整內容優先":
            current_anchor = paragraph_slots[-1]["paragraph"]
            for index, item in unmatched:
                prototype = nearest_prototype(current_anchor, item["kind"])
                inserted = _new_word_paragraph_like(prototype, item["text"], kind=item["kind"])
                current_anchor.addnext(inserted)
                current_anchor = inserted
                consumed.add(index)
                inserted_by_kind[item["kind"]] += 1
                fallback_appended_blocks += 1
        ignored_inferred_blocks = sum(
            1 for index, item in enumerate(structured_blocks)
            if item.get("target_origin") == "exact_heading_match" and index not in consumed
        )
        omitted_targeted_blocks = sum(
            1 for index, item in enumerate(structured_blocks)
            if item.get("explicit_target") and index not in consumed
        )
        omitted_targeted_blocks += len(table_audit.get("unmatched_tables", []))
        omitted_targeted_blocks += len(table_audit.get("unmatched_fields", []))
        omitted_targeted_blocks += len(table_audit.get("blank_requested_tables", []))
        omitted_targeted_blocks += len(table_audit.get("unchanged_requested_tables", []))

        section_mapping = []
        for section_id in dict.fromkeys(
            item.get("section_id") for item in structured_blocks
            if item.get("explicit_target") and item.get("section_id")
        ):
            expected_indexes = [
                index for index, item in enumerate(structured_blocks)
                if item.get("explicit_target") and item.get("section_id") == section_id
            ]
            written_indexes = [index for index in expected_indexes if index in consumed]
            section_mapping.append({
                "section_id": section_id,
                "expected_blocks": len(expected_indexes),
                "written_blocks": len(written_indexes),
                "missing_blocks": len(expected_indexes) - len(written_indexes),
                "status": "pass" if len(expected_indexes) == len(written_indexes) else "failed",
            })

        changed_nodes = 0
        for slot in paragraph_slots:
            if id(slot) not in assignments:
                continue
            changed_nodes += _set_word_text(slot["nodes"], assignments[id(slot)])
        changed_nodes += sum(inserted_by_kind.values())
        changed_nodes += int(table_audit.get("written_cells", 0))

        replacement_payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
        for item in zin.infolist():
            payload = replacement_payload if item.filename == "word/document.xml" else zin.read(item.filename)
            if item.filename == "word/settings.xml":
                payload = _enable_update_fields(payload)
            zout.writestr(item, payload)

    return output.getvalue(), {
        "mode": "local_structured_fill",
        "model_calls": 0,
        "template_slots": len(paragraph_slots),
        "strategy": "explicit_or_unique_exact_heading",
        "document_strategy": document_strategy,
        "inferred_heading_sections": len(inferred_sections),
        "inferred_blocks": inferred_block_count,
        "ignored_inferred_blocks": ignored_inferred_blocks,
        "skipped_unwritable_blocks": 0,
        "inserted_paragraphs": sum(inserted_by_kind.values()),
        "inserted_by_kind": inserted_by_kind,
        "fallback_appended_blocks": fallback_appended_blocks,
        "omitted_targeted_blocks": omitted_targeted_blocks,
        "strategy_condensed_blocks": strategy_omitted_blocks,
        "permanent_ids": permanent_ids,
        "table_mapping": table_audit,
        "section_mapping": section_mapping,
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


IMAGE_MARKER_RE = re.compile(
    r"^\[\[IMAGE:([^|\]]+)\|([^|\]]+)(?:\|([^\]]+))?\]\]$",
    re.IGNORECASE | re.MULTILINE,
)


def insert_document_assets(
    data: bytes,
    content: str,
    assets: list[dict] | None,
) -> tuple[bytes, str, dict]:
    """Insert explicitly requested image assets and resolve deterministic figure refs.

    Protocol: ``[[IMAGE:section_id|asset_name|caption]]`` and
    ``[[REF:asset_name]]``. Existing document images are never removed.
    """
    markers = [
        {
            "section_id": match.group(1).strip(),
            "asset_name": match.group(2).strip(),
            "caption": (match.group(3) or Path(match.group(2).strip()).stem).strip(),
        }
        for match in IMAGE_MARKER_RE.finditer(str(content))
    ]
    audit = {
        "requested": len(markers),
        "inserted": 0,
        "missing_assets": [],
        "missing_sections": [],
        "captions": [],
        "resolved_references": 0,
    }
    if not markers:
        return data, content, audit
    asset_map = {str(item.get("name", "")).lower(): item for item in (assets or [])}
    schema = extract_docx_template_schema(data)
    section_titles = {
        _normalize_slot_id(item["section_id"]): item["title"]
        for item in schema.get("sections", [])
    }
    document = Document(BytesIO(data))
    anchors: dict[str, object] = {}
    for marker in markers:
        section_id = _normalize_slot_id(marker["section_id"])
        title = section_titles.get(section_id)
        if not title:
            audit["missing_sections"].append(marker["section_id"])
            continue
        anchor = anchors.get(section_id)
        if anchor is None:
            paragraphs = document.paragraphs
            heading_index = next(
                (index for index, paragraph in enumerate(paragraphs) if paragraph.text.strip() == title.strip()),
                None,
            )
            if heading_index is not None:
                anchor = paragraphs[heading_index]
                for paragraph in paragraphs[heading_index + 1:]:
                    if str(paragraph.style.name or "").lower().startswith("heading"):
                        break
                    anchor = paragraph
        if anchor is None:
            audit["missing_sections"].append(marker["section_id"])
            continue
        asset = asset_map.get(marker["asset_name"].lower())
        if not asset or not isinstance(asset.get("data"), bytes):
            audit["missing_assets"].append(marker["asset_name"])
            continue
        figure_number = audit["inserted"] + 1
        picture_paragraph = document.add_paragraph()
        try:
            picture_paragraph.add_run().add_picture(BytesIO(asset["data"]), width=Inches(6.0))
        except Exception:
            picture_paragraph._element.getparent().remove(picture_paragraph._element)
            audit["missing_assets"].append(marker["asset_name"])
            continue
        anchor._p.addnext(picture_paragraph._p)
        caption_paragraph = document.add_paragraph()
        caption_text = f"圖 {figure_number}　{marker['caption']}"
        caption_paragraph.add_run(caption_text)
        if "Caption" in [style.name for style in document.styles]:
            caption_paragraph.style = "Caption"
        picture_paragraph._p.addnext(caption_paragraph._p)
        anchors[section_id] = caption_paragraph
        marker["label"] = f"圖 {figure_number}"
        audit["captions"].append(caption_text)
        audit["inserted"] += 1
    transformed = str(content)
    for marker in markers:
        if marker.get("label"):
            reference_pattern = re.compile(
                r"\[\[REF:" + re.escape(marker["asset_name"]) + r"\]\]",
                re.IGNORECASE,
            )
            transformed, count = reference_pattern.subn(marker["label"], transformed)
            audit["resolved_references"] += count
    output = BytesIO()
    document.save(output)
    return output.getvalue(), transformed, audit


def audit_document_navigation(data: bytes) -> dict:
    """Report figures, captions, TOC/figure-list fields, and unresolved markers."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        settings = ET.fromstring(archive.read("word/settings.xml")) if "word/settings.xml" in archive.namelist() else None
    texts = "\n".join(node.text or "" for node in root.iter(f"{{{WORD_NS}}}t"))
    instructions = " ".join(node.text or "" for node in root.iter(f"{{{WORD_NS}}}instrText"))
    update = None if settings is None else settings.find(f"{{{WORD_NS}}}updateFields")
    return {
        "figures": len(root.xpath(".//*[local-name()='drawing']")),
        "captions": len(re.findall(r"(?:^|\n)圖\s*\d+", texts)),
        "has_toc": bool(re.search(r"\bTOC\b", instructions, re.IGNORECASE)),
        "has_table_of_figures": bool(re.search(r"\bTOC\b[^\n]*\\c", instructions, re.IGNORECASE)),
        "update_fields_on_open": bool(update is not None and update.get(f"{{{WORD_NS}}}val", "true") != "false"),
        "unresolved_image_markers": len(re.findall(r"\[\[(?:IMAGE|REF):", texts, re.IGNORECASE)),
    }


@lru_cache(maxsize=1)
def _installed_font_names() -> set[str]:
    names: set[str] = set()
    if os.name == "nt":
        try:
            import winreg

            for hive, key_name in (
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts"),
            ):
                try:
                    with winreg.OpenKey(hive, key_name) as key:
                        for index in range(winreg.QueryInfoKey(key)[1]):
                            display_name, path, _kind = winreg.EnumValue(key, index)
                            display_name = re.sub(r"\s*\([^)]*\)\s*$", "", display_name).strip()
                            names.add(display_name.casefold())
                            names.update(
                                item.strip().casefold()
                                for item in re.split(r"\s*&\s*", display_name)
                                if item.strip()
                            )
                            names.add(Path(str(path)).stem.casefold())
                except OSError:
                    continue
        except (ImportError, OSError):
            pass
    else:
        fc_list = shutil.which("fc-list")
        if fc_list:
            try:
                completed = subprocess.run(
                    [fc_list, ":", "family"], capture_output=True, text=True, timeout=20
                )
                for line in completed.stdout.splitlines():
                    names.update(item.strip().casefold() for item in line.split(",") if item.strip())
            except (OSError, subprocess.TimeoutExpired):
                pass
    return names


def audit_docx_fonts(data: bytes) -> dict:
    """Report explicit DOCX fonts that are unavailable on the current host."""
    requested: set[str] = set()
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        for name in archive.namelist():
            if not name.endswith(".xml") or not (
                name == "word/document.xml"
                or name == "word/styles.xml"
                or name.startswith("word/header")
                or name.startswith("word/footer")
            ):
                continue
            try:
                root = ET.fromstring(archive.read(name))
            except ET.XMLSyntaxError:
                continue
            for fonts in root.iter(f"{{{WORD_NS}}}rFonts"):
                for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
                    value = fonts.get(f"{{{WORD_NS}}}{attribute}", "").strip()
                    if value:
                        requested.add(value)
    installed = _installed_font_names()
    if not installed:
        return {
            "status": "not_available",
            "requested_fonts": sorted(requested),
            "missing_fonts": [],
            "message": "無法取得本機字型清單",
        }
    aliases = {
        "新細明體": {"pmingliu", "pmingliu-extb"},
        "細明體": {"mingliu", "mingliu-extb"},
        "標楷體": {"dfkai-sb", "kaiu"},
    }
    missing = sorted(
        font for font in requested
        if font.casefold() not in installed
        and not (aliases.get(font, set()) & installed)
    )
    return {
        "status": "warning" if missing else "pass",
        "requested_fonts": sorted(requested),
        "missing_fonts": missing,
        "message": "所有明確指定字型均可用" if not missing else "部分 DOCX 字型在本機不存在",
    }


def audit_docx_layout(data: bytes, *, reference_data: bytes | None = None) -> dict:
    """Detect newly introduced structural outliers that commonly produce Word reflow."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    usable_width = _usable_page_width(root)
    oversized_body: list[dict] = []
    centered_long_text: list[dict] = []
    for index, paragraph in enumerate(root.iter(f"{{{WORD_NS}}}p"), 1):
        if any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in paragraph.iterancestors()):
            continue
        text = _xml_text(paragraph)
        if not text:
            continue
        style = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}pStyle")
        style_id = "" if style is None else style.get(f"{{{WORD_NS}}}val", "")
        if _is_heading_style(style_id, style_names):
            continue
        points = _direct_font_points(paragraph)
        if len(text) >= 40 and points > 16:
            oversized_body.append({"paragraph": index, "font_points": points, "preview": text[:80]})
        alignment = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}jc")
        if (
            len(text) >= 80
            and alignment is not None
            and alignment.get(f"{{{WORD_NS}}}val", "") in {"center", "right"}
        ):
            centered_long_text.append({"paragraph": index, "preview": text[:80]})
    overwide_tables: list[dict] = []
    for index, table in enumerate(root.iter(f"{{{WORD_NS}}}tbl"), 1):
        width = sum(
            int(column.get(f"{{{WORD_NS}}}w", "0"))
            for column in table.findall(f"{{{WORD_NS}}}tblGrid/{{{WORD_NS}}}gridCol")
            if column.get(f"{{{WORD_NS}}}w", "0").isdigit()
        )
        if width > usable_width + 20:
            overwide_tables.append({"table": index, "width": width, "usable_width": usable_width})
    joined_text = "\n".join(_xml_text(paragraph) for paragraph in root.iter(f"{{{WORD_NS}}}p"))
    leaked_knowledge_ids = sorted(set(re.findall(r"K[0-9A-F]{12}", joined_text, re.IGNORECASE)))
    baseline = audit_docx_layout(reference_data) if reference_data is not None else None
    new_counts = {
        "oversized_body_paragraphs": max(
            0, len(oversized_body) - len((baseline or {}).get("oversized_body_paragraphs", []))
        ),
        "centered_long_paragraphs": max(
            0, len(centered_long_text) - len((baseline or {}).get("centered_long_paragraphs", []))
        ),
        "overwide_tables": max(0, len(overwide_tables) - len((baseline or {}).get("overwide_tables", []))),
        "leaked_knowledge_ids": len([
            value for value in leaked_knowledge_ids
            if value not in (baseline or {}).get("leaked_knowledge_ids", [])
        ]),
    }
    blocking = any(new_counts.values())
    return {
        "status": "failed" if blocking else "pass",
        "severity": "blocking" if blocking else "none",
        "oversized_body_paragraphs": oversized_body,
        "centered_long_paragraphs": centered_long_text,
        "overwide_tables": overwide_tables,
        "leaked_knowledge_ids": leaked_knowledge_ids,
        "usable_width": usable_width,
        "new_outlier_counts": new_counts,
        "baseline_counts": None if baseline is None else {
            "oversized_body_paragraphs": len(baseline.get("oversized_body_paragraphs", [])),
            "centered_long_paragraphs": len(baseline.get("centered_long_paragraphs", [])),
            "overwide_tables": len(baseline.get("overwide_tables", [])),
            "leaked_knowledge_ids": len(baseline.get("leaked_knowledge_ids", [])),
        },
    }


def audit_docx_permanent_anchors(data: bytes, expected_schema: dict) -> dict:
    """Verify that section and table locators survive the write round trip."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    section_markers = {
        marker.get(f"{{{WORD_NS}}}name", "").removeprefix("BDBU_S_")
        for marker in root.findall(f".//{{{WORD_NS}}}bookmarkStart")
        if marker.get(f"{{{WORD_NS}}}name", "").startswith("BDBU_S_")
    }
    table_markers = {
        _table_caption_id(table) for table in root.iter(f"{{{WORD_NS}}}tbl") if _table_caption_id(table)
    }
    expected_section_markers = {}
    for item in expected_schema.get("sections", []):
        marker = _normalize_slot_id(item["section_id"])
        if len(marker) > 30:
            marker = marker[:20] + hashlib.sha256(marker.encode("utf-8")).hexdigest()[:8]
        expected_section_markers[item["section_id"]] = marker
    missing_sections = [
        section_id for section_id, marker in expected_section_markers.items() if marker not in section_markers
    ]
    missing_tables = [
        item["table_id"] for item in expected_schema.get("tables", [])
        if _normalize_slot_id(item["table_id"]) not in {_normalize_slot_id(value) for value in table_markers}
    ]
    return {
        "status": "failed" if missing_sections or missing_tables else "pass",
        "severity": "blocking" if missing_sections or missing_tables else "none",
        "missing_sections": missing_sections,
        "missing_tables": missing_tables,
        "section_anchors": len(section_markers),
        "table_anchors": len(table_markers),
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


def _render_text_diagnostics(extracted_pages: list[str]) -> tuple[list[str], list[str]]:
    """Separate content-hygiene warnings from render-blocking defects."""
    warnings: list[str] = []
    issues: list[str] = []
    joined_text = "\n".join(extracted_pages)
    warning_patterns = {
        "unresolved Markdown bold markers": r"\*\*",
        "unresolved Markdown code fences": r"```",
        "unresolved LaTeX command text": (
            r"\\(?:rightarrow|leftarrow|xrightarrow|xleftarrow|begin|end|frac|sqrt|"
            r"text|mathrm|mathbf|mathit|operatorname)(?:\b|\s*\{)"
        ),
        # Require a brace for unknown commands so C:\Users\BDBU and UNC paths
        # are not misclassified as LaTeX.
        "unresolved other LaTeX command text": r"\\[A-Za-z]+\s*\{",
        "unresolved section markers": r"\[\[SECTION:[^\]]+\]\]",
    }
    for label, pattern in warning_patterns.items():
        if re.search(pattern, joined_text, re.IGNORECASE):
            warnings.append(label)
    blank_pages = [index + 1 for index, text in enumerate(extracted_pages) if len(text.strip()) < 5]
    if len(blank_pages) > max(1, len(extracted_pages) // 10):
        issues.append(f"excess blank pages: {blank_pages}")
    return warnings, issues


def render_preview(data: bytes, filename: str) -> dict:
    suffix = Path(filename).suffix.lower()
    result = {"status": "not_available", "message": "未找到可用的渲染工具", "images": [], "pdf": None}
    with tempfile.TemporaryDirectory(prefix="bdbu_document_qa_") as temp_name:
        temp = Path(temp_name)
        source = temp / Path(filename).name
        source.write_bytes(data)
        pdf_path = source if suffix == ".pdf" else None
        if suffix != ".pdf":
            if suffix != ".docx":
                result["message"] = f"不支援 {suffix} 的視覺渲染"
                return result
            try:
                pdf_data, conversion = convert_docx_to_pdf(data, filename, prefer_word=True)
            except Exception as exc:
                result["message"] = f"Office 轉檔失敗：{exc}"
                return result
            pdf_path = temp / f"{source.stem}.pdf"
            pdf_path.write_bytes(pdf_data)
            result["engine"] = conversion.get("engine")
        result["pdf"] = pdf_path.read_bytes()
        qa_issues = []
        qa_warnings = []
        try:
            rendered_reader = PdfReader(BytesIO(result["pdf"]))
            extracted_pages = [page.extract_text() or "" for page in rendered_reader.pages]
            qa_warnings, qa_issues = _render_text_diagnostics(extracted_pages)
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
                warning_text = ("；內容警告：" + "、".join(qa_warnings)) if qa_warnings else ""
                result.update(
                    status="rendered",
                    message=f"已渲染 {len(images)} 頁供視覺檢查。{warning_text}",
                    images=images,
                    warnings=qa_warnings,
                )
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
                    "  $doc = $word.Documents.Open($InputDocx, $false, $false)\n"
                    "  $doc.Fields.Update() | Out-Null\n"
                    "  foreach ($toc in $doc.TablesOfContents) { $toc.Update() }\n"
                    "  foreach ($tof in $doc.TablesOfFigures) { $tof.Update() }\n"
                    "  $doc.Save()\n"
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
