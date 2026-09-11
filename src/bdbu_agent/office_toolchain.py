import json
import hashlib
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from collections import Counter
from functools import lru_cache
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from typing import Iterable
from lxml import etree as ET
from docx import Document
from docx.shared import Inches

from pypdf import PdfReader, PdfWriter

from .document_ir import DocumentIR, document_ir_to_writer_text, normalize_document_text
from .office_worker import OfficeWorkerTimeout, office_capacity, run_office_process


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
    # styles.xml and a document-level .rels part are optional in a minimal,
    # standards-conformant WordprocessingML package.  Requiring them rejected
    # documents that Microsoft Word opens without repair.
    required = {"[Content_Types].xml", "_rels/.rels", "word/document.xml"}
    errors: list[str] = []
    relationship_count = 0
    try:
        archive_context = zipfile.ZipFile(BytesIO(data), "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"Word OOXML 完整性驗證失敗：DOCX ZIP 無效：{exc}") from exc

    with archive_context as archive:
        names = [item.filename for item in archive.infolist()]
        name_set = set(names)
        duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
        if duplicates:
            errors.append("重複 ZIP 元件：" + "、".join(duplicates[:12]))
        corrupt = archive.testzip()
        if corrupt:
            errors.append(f"ZIP CRC 錯誤：{corrupt}")
        missing = sorted(required - name_set)
        if missing:
            errors.append("缺少必要元件：" + "、".join(missing))

        parsed_parts: dict[str, ET._Element] = {}
        for name in names:
            if not (name.endswith(".xml") or name.endswith(".rels")):
                continue
            try:
                root = ET.fromstring(archive.read(name))
                parsed_parts[name] = root
            except ET.XMLSyntaxError as exc:
                errors.append(f"{name} XML 無效：{exc}")
                continue
            for element in root.iter():
                ignorable = element.get(
                    "{http://schemas.openxmlformats.org/markup-compatibility/2006}Ignorable"
                )
                if not ignorable:
                    continue
                namespace_map: dict[str, str] = {}
                current = element
                while current is not None:
                    namespace_map.update({
                        key: value for key, value in (current.nsmap or {}).items() if key
                    })
                    current = current.getparent()
                unresolved = sorted(prefix for prefix in ignorable.split() if prefix not in namespace_map)
                if unresolved:
                    errors.append(f"{name} mc:Ignorable 未宣告：{', '.join(unresolved)}")

        content_types = parsed_parts.get("[Content_Types].xml")
        if content_types is not None:
            default_values = [
                str(item.get("Extension") or "").casefold()
                for item in content_types if ET.QName(item).localname == "Default"
            ]
            override_values = [
                str(item.get("PartName") or "").lstrip("/")
                for item in content_types if ET.QName(item).localname == "Override"
            ]
            defaults = set(default_values)
            overrides = set(override_values)
            duplicate_defaults = sorted(
                value for value, count in Counter(default_values).items() if value and count > 1
            )
            duplicate_overrides = sorted(
                value for value, count in Counter(override_values).items() if value and count > 1
            )
            if duplicate_defaults:
                errors.append("[Content_Types].xml 重複副檔名宣告：" + "、".join(duplicate_defaults[:12]))
            if duplicate_overrides:
                errors.append("[Content_Types].xml 重複元件宣告：" + "、".join(duplicate_overrides[:12]))
            for part_name in names:
                if part_name == "[Content_Types].xml" or part_name.endswith("/"):
                    continue
                extension = (
                    "rels" if part_name.endswith(".rels")
                    else Path(part_name).suffix.lstrip(".").casefold()
                )
                if part_name not in overrides and extension not in defaults:
                    errors.append(f"[Content_Types].xml 未宣告元件：{part_name}")

        relationship_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        for rels_name, root in parsed_parts.items():
            if not rels_name.endswith(".rels"):
                continue
            relationships = list(root.iter(f"{{{relationship_ns}}}Relationship"))
            relationship_count += len(relationships)
            rel_ids = [str(item.get("Id") or "") for item in relationships]
            if any(not value for value in rel_ids):
                errors.append(f"{rels_name} 含空白 relationship ID")
            duplicate_rel_ids = sorted(
                value for value, count in Counter(rel_ids).items() if value and count > 1
            )
            if duplicate_rel_ids:
                errors.append(f"{rels_name} 重複 relationship ID：{', '.join(duplicate_rel_ids)}")
            source_dir = "" if rels_name == "_rels/.rels" else posixpath.dirname(
                posixpath.dirname(rels_name)
            )
            for relationship in relationships:
                if str(relationship.get("TargetMode") or "").casefold() == "external":
                    continue
                target = str(relationship.get("Target") or "").split("#", 1)[0]
                if not target:
                    errors.append(f"{rels_name} 包含空的 relationship target")
                    continue
                resolved = posixpath.normpath(
                    target.lstrip("/") if target.startswith("/")
                    else posixpath.join(source_dir, target)
                )
                if resolved.startswith("../") or resolved not in name_set:
                    errors.append(f"{rels_name} relationship target 不存在：{target}")

        id_specs = (
            (f".//{{{WORD_NS}}}sdtPr/{{{WORD_NS}}}id", f"{{{WORD_NS}}}val", "content control"),
            (
                ".//{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr",
                "id", "drawing",
            ),
            (".//*[local-name()='cNvPr']", "id", "drawing non-visual"),
            (f".//{{{WORD_NS}}}p", f"{{{WORD_2010_NS}}}paraId", "paragraph"),
        )
        for part_name, root in parsed_parts.items():
            if not part_name.startswith("word/") or not part_name.endswith(".xml"):
                continue
            for xpath, attribute, label in id_specs:
                elements = root.xpath(xpath) if "local-name()" in xpath else root.findall(xpath)
                values = [item.get(attribute, "") for item in elements if item.get(attribute)]
                repeated = sorted(value for value, count in Counter(values).items() if count > 1)
                if repeated:
                    errors.append(f"{part_name} 重複 {label} ID：{', '.join(repeated[:12])}")
                if label in {"drawing", "drawing non-visual"}:
                    invalid = sorted({
                        value for value in values
                        if not str(value).isdigit() or int(str(value)) <= 0
                    })
                    if invalid:
                        errors.append(f"{part_name} 無效 {label} ID：{', '.join(invalid[:12])}")

            starts = [
                item.get(f"{{{WORD_NS}}}id", "")
                for item in root.findall(f".//{{{WORD_NS}}}bookmarkStart")
            ]
            ends = [
                item.get(f"{{{WORD_NS}}}id", "")
                for item in root.findall(f".//{{{WORD_NS}}}bookmarkEnd")
            ]
            if Counter(starts) != Counter(ends):
                errors.append(f"{part_name} bookmark start/end 無法配對")
            repeated_starts = sorted(
                value for value, count in Counter(starts).items() if value and count > 1
            )
            if repeated_starts:
                errors.append(f"{part_name} 重複 bookmark ID：{', '.join(repeated_starts[:12])}")
            active_bookmarks: set[str] = set()
            invalid_order = False
            for element in root.iter():
                if element.tag == f"{{{WORD_NS}}}bookmarkStart":
                    active_bookmarks.add(element.get(f"{{{WORD_NS}}}id", ""))
                elif element.tag == f"{{{WORD_NS}}}bookmarkEnd":
                    identity = element.get(f"{{{WORD_NS}}}id", "")
                    if identity not in active_bookmarks:
                        invalid_order = True
                    else:
                        active_bookmarks.remove(identity)
            if invalid_order or active_bookmarks:
                errors.append(f"{part_name} bookmark 配對順序無效")

        document_root = parsed_parts.get("word/document.xml")
        if document_root is not None:
            body = document_root.find(f"{{{WORD_NS}}}body")
            if body is not None:
                direct_sections = [child for child in body if child.tag == f"{{{WORD_NS}}}sectPr"]
                if len(direct_sections) > 1 or (direct_sections and body[-1] is not direct_sections[0]):
                    errors.append("word/document.xml 最終 sectPr 數量或位置無效")

    if errors:
        raise ValueError("Word OOXML 完整性驗證失敗：" + "；".join(errors[:12]))
    return {
        "status": "valid", "errors": [], "required_parts": len(required),
        "parts": len(name_set), "relationships": relationship_count,
    }


def repair_docx_nonvisual_ids(data: bytes) -> tuple[bytes, dict]:
    """Deterministically repair duplicate/zero drawing IDs in a DOCX package.

    ``wp:docPr/@id`` and DrawingML ``cNvPr/@id`` are local non-visual
    identities, not relationship IDs.  Renumbering only duplicate, non-numeric
    or non-positive values is therefore safe and does not alter image or chart
    relationships.  Final outputs still pass the strict package validator.
    """
    source = BytesIO(data)
    output = BytesIO()
    repaired: list[dict] = []
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            payload = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                root = ET.fromstring(payload)
                domains = (
                    (
                        "drawing",
                        list(root.iter(
                            "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"
                        )),
                    ),
                    (
                        "drawing_non_visual",
                        list(root.xpath(".//*[local-name()='cNvPr']")),
                    ),
                )
                changed = False
                for label, elements in domains:
                    valid_values = {
                        int(str(element.get("id")))
                        for element in elements
                        if str(element.get("id") or "").isdigit() and int(str(element.get("id"))) > 0
                    }
                    next_value = max(valid_values or {0}) + 1
                    seen: set[int] = set()
                    for element in elements:
                        raw = str(element.get("id") or "")
                        numeric = int(raw) if raw.isdigit() else 0
                        if numeric > 0 and numeric not in seen:
                            seen.add(numeric)
                            continue
                        while next_value in seen:
                            next_value += 1
                        element.set("id", str(next_value))
                        repaired.append({
                            "part": item.filename,
                            "kind": label,
                            "old": raw,
                            "new": str(next_value),
                        })
                        seen.add(next_value)
                        next_value += 1
                        changed = True
                if changed:
                    payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            zout.writestr(item, payload)
    # Preserve byte identity (including signatures/custom ZIP metadata) when
    # no repair was necessary.  Only a repairable ID defect justifies
    # recompiling the package.
    compiled = output.getvalue() if repaired else data
    return compiled, {
        "status": "repaired" if repaired else "unchanged",
        "count": len(repaired),
        "items": repaired,
    }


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
    allowed_exact = {str(item).strip(): str(item).strip() for item in allowed_table_ids}
    allowed_aliases: dict[str, set[str]] = {}
    for item in allowed_exact:
        allowed_aliases.setdefault(_normalize_slot_id(item), set()).add(item)

    def allowed_table_target(value: str) -> str | None:
        requested = str(value).strip()
        if requested in allowed_exact:
            return allowed_exact[requested]
        candidates = allowed_aliases.get(_normalize_slot_id(requested), set())
        return next(iter(candidates)) if len(candidates) == 1 else None
    structured_blocks: list[dict] = []
    generated_tables: list[dict] = []
    for section in document.sections:
        # Preserve the exact permanent locator. Punctuation is meaningful for
        # BDBU_SECTION tags and collision IDs such as ``title--A1B2C3D4``.
        section_id = str(section.section_id).strip()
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
            elif block.type == "table" and allowed_table_target(block.table_id) is not None:
                table_target = allowed_table_target(block.table_id)
                headers = [_normalize_slot_id(item) for item in block.headers]
                duplicate_headers = sorted({item for item in headers if item and headers.count(item) > 1})
                row_width_mismatches = [
                    {"row": index, "expected": len(headers), "actual": len(row)}
                    for index, row in enumerate(block.rows) if len(row) != len(headers)
                ]
                generated_tables.append({
                    "table_id": table_target,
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
                    "duplicate_headers": duplicate_headers,
                    "row_width_mismatches": row_width_mismatches,
                })
            elif block.type == "table":
                # An uncontracted table has no safe template cell target. Keep
                # every value as explicit body content instead of silently
                # dropping it from the formal document.
                for row in block.rows:
                    pairs = [
                        f"{block.headers[index] or f'欄位 {index + 1}'}：{_plain_word_text(value)}"
                        for index, value in enumerate(row)
                        if index < len(block.headers) and _plain_word_text(value)
                    ]
                    if pairs:
                        structured_blocks.append({
                            "text": "；".join(pairs),
                            "kind": "body",
                            "level": None,
                            "section_id": section_id,
                            "explicit_target": True,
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
            explicit_section = section_marker.group(1).strip()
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
            active = {"table_id": table_marker.group(1).strip(), "headers": [], "rows": []}
            continue
        if re.fullmatch(r"\[\[END_TABLE\]\]", line, re.IGNORECASE):
            if active:
                tables.append(active)
                active = None
            continue
        field_marker = re.fullmatch(r"\[\[FIELD:([^\.\]]+)\.([^\]]+)\]\]\s*(.*)", line, re.IGNORECASE)
        if field_marker:
            table_id = field_marker.group(1).strip()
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


def semantic_field_id(value: str, index: int = 0) -> str:
    """Public canonical field identity shared by writer and round-trip QA."""
    return _semantic_field_id(value, index)


def _xml_text(element: ET._Element) -> str:
    return "".join(node.text or "" for node in element.iter(f"{{{WORD_NS}}}t")).strip()


def _ordered_word_body_elements(root: ET._Element) -> list[ET._Element]:
    """Return body paragraphs/tables in one deterministic OOXML order.

    Word permits both paragraphs and tables to be wrapped in one or more content
    controls.  Tables may also be nested inside cells.  Older code used a mix of
    ``body.findall`` and recursive iteration, so the schema's Nth table could be
    different from the writer's Nth table.  Every template stage now consumes
    this same walker.
    """
    body = root.find(f"{{{WORD_NS}}}body")
    if body is None:
        return []
    output: list[ET._Element] = []

    def visit(parent: ET._Element, *, inside_table: bool = False) -> None:
        for child in parent:
            if child.tag == f"{{{WORD_NS}}}p":
                if not inside_table:
                    output.append(child)
                continue
            if child.tag == f"{{{WORD_NS}}}tbl":
                output.append(child)
                # Nested tables remain addressable, but their cell paragraphs
                # are never exposed as ordinary body writing slots.
                visit(child, inside_table=True)
                continue
            visit(child, inside_table=inside_table)

    visit(body)
    return output


def _ordered_word_tables(root: ET._Element) -> list[ET._Element]:
    return [
        element for element in _ordered_word_body_elements(root)
        if element.tag == f"{{{WORD_NS}}}tbl"
    ]


def _table_rows(table: ET._Element) -> list[list[ET._Element]]:
    return [row.findall(f"{{{WORD_NS}}}tc") for row in table.findall(f"{{{WORD_NS}}}tr")]


def _cell_grid_span(cell: ET._Element) -> int:
    element = cell.find(f"{{{WORD_NS}}}tcPr/{{{WORD_NS}}}gridSpan")
    try:
        return max(1, int(element.get(f"{{{WORD_NS}}}val", "1"))) if element is not None else 1
    except ValueError:
        return 1


def _is_vmerge_continuation(cell: ET._Element) -> bool:
    element = cell.find(f"{{{WORD_NS}}}tcPr/{{{WORD_NS}}}vMerge")
    return element is not None and element.get(f"{{{WORD_NS}}}val", "continue") != "restart"


def _row_grid_cells(row: list[ET._Element]) -> list[dict]:
    output: list[dict] = []
    grid_column = 0
    for physical_column, cell in enumerate(row):
        span = _cell_grid_span(cell)
        output.append({
            "cell": cell,
            "physical_column": physical_column,
            "grid_column": grid_column,
            "grid_span": span,
            "vmerge_continuation": _is_vmerge_continuation(cell),
        })
        grid_column += span
    return output


def _cell_for_grid_column(row: list[ET._Element], grid_column: int) -> ET._Element | None:
    for item in _row_grid_cells(row):
        start = int(item["grid_column"])
        if start <= grid_column < start + int(item["grid_span"]):
            return None if item["vmerge_continuation"] else item["cell"]
    return None


def _table_caption_contract(table: ET._Element) -> dict:
    caption = table.find(f"{{{WORD_NS}}}tblPr/{{{WORD_NS}}}tblCaption")
    value = "" if caption is None else caption.get(f"{{{WORD_NS}}}val", "")
    if not value.startswith("BDBU_TABLE:"):
        return {}
    parts = [item.strip() for item in re.split(r"[;|]", value.removeprefix("BDBU_TABLE:"))]
    # The caption is the permanent identity. Preserve it byte-for-byte (apart
    # from surrounding whitespace); normalization is only for lookup aliases.
    contract: dict = {"table_id": parts[0].strip() if parts else ""}
    for item in parts[1:]:
        key, separator, raw = item.partition("=")
        normalized_key = key.strip().casefold()
        normalized_value = raw.strip()
        if normalized_key == "required":
            contract["required"] = (
                True if not separator else normalized_value.casefold() in {"1", "true", "yes", "required"}
            )
        elif normalized_key == "min_rows" and separator:
            try:
                contract["min_rows"] = max(0, int(normalized_value))
            except ValueError:
                pass
        elif normalized_key == "required_fields" and separator:
            contract["required_fields"] = {
                _semantic_field_id(field.strip())
                for field in re.split(r"[,，]", normalized_value) if field.strip()
            }
    return contract


def _table_caption_id(table: ET._Element) -> str:
    return str(_table_caption_contract(table).get("table_id") or "")


def _table_schema(table: ET._Element, section_id: str, table_index: int) -> dict:
    rows = _table_rows(table)
    header_cells = rows[0] if rows else []
    headers = [_xml_text(cell) for cell in header_cells]
    signature = "|".join(_normalize_slot_id(item) for item in headers)
    caption_contract = _table_caption_contract(table)
    stable = str(caption_contract.get("table_id") or "")
    if not stable:
        digest = hashlib.sha256(f"{section_id}|{table_index}|{signature}".encode("utf-8")).hexdigest()[:8]
        stable = f"table_{section_id or 'document'}_{table_index + 1}_{digest}"
    row_geometry = [_row_grid_cells(row) for row in rows]
    logical_widths = [
        sum(int(item["grid_span"]) for item in row)
        for row in row_geometry
    ]
    has_merged_geometry = any(
        int(item["grid_span"]) > 1 or item["vmerge_continuation"]
        for row in row_geometry for item in row
    )
    has_vertical_merge = any(
        item["vmerge_continuation"] for row in row_geometry for item in row
    )
    is_decorative = len(rows) == 1 and len(header_cells) == 1
    is_form = not is_decorative and bool(rows) and (
        any(not item for item in headers)
        or any(width != logical_widths[0] for width in logical_widths[1:])
    )
    fields = []
    if is_decorative:
        fields = []
    elif is_form:
        for row_index, row in enumerate(rows):
            for cell_index in range(0, len(row) - 1, 2):
                label = _xml_text(row[cell_index]).strip().rstrip(":：")
                if (
                    not label
                    or _is_vmerge_continuation(row[cell_index])
                    or _is_vmerge_continuation(row[cell_index + 1])
                ):
                    continue
                field_id = _semantic_field_id(label, len(fields))
                fields.append({
                    "field_id": field_id,
                    "title": label,
                    "row": row_index,
                    "column": cell_index + 1,
                    "label_column": cell_index,
                    # Blank template cells are writable slots, not proof that
                    # the business field is mandatory. Only explicit visual
                    # labels or a BDBU caption contract make a field required.
                    "required": bool(re.search(r"(?:^\s*\*|\brequired\b|必填)", label, re.IGNORECASE)),
                    "grid_column": _row_grid_cells(row)[cell_index + 1]["grid_column"],
                    "permanent_id": "F" + hashlib.sha256(
                        f"{stable}|{row_index}|{cell_index}".encode()
                    ).hexdigest()[:12].upper(),
                })
    else:
        fields = []
        for index, header in enumerate(headers):
            descriptor = row_geometry[0][index]
            if descriptor["vmerge_continuation"]:
                continue
            fields.append({
                "field_id": _semantic_field_id(header, index),
                "title": header or f"欄位 {index + 1}",
                "column": index,
                "grid_column": descriptor["grid_column"],
                "grid_span": descriptor["grid_span"],
                "label_column": index,
                "required": bool(re.search(r"(?:^\s*\*|\brequired\b|必填)", header, re.IGNORECASE)),
                "permanent_id": "F" + hashlib.sha256(f"{stable}|{index}".encode()).hexdigest()[:12].upper(),
            })
    if is_decorative:
        required = False
    elif is_form:
        blank_writable_fields = sum(
            int(field.get("row", 0)) < len(rows)
            and int(field.get("column", 0)) < len(rows[int(field.get("row", 0))])
            and not _xml_text(rows[int(field.get("row", 0))][int(field.get("column", 0))])
            for field in fields
        )
        # A coherent label/value form with blank value slots is a conservative
        # writable contract. Isolated or irregular blanks remain optional.
        required = len(fields) >= 2 and blank_writable_fields >= 2
    else:
        # A header-only table is frequently decorative/navigation chrome.  It
        # is not a writable required table unless the template contains at
        # least one data-row slot.  Blank cells in that slot make the contract
        # explicit and require at least one generated record.
        required = not has_vertical_merge and bool(fields) and len(rows) > 1 and all(
            not _xml_text(cell) for row in rows[1:] for cell in row
        )
    if "required" in caption_contract:
        required = bool(caption_contract["required"])
    explicit_required_fields = set(caption_contract.get("required_fields") or set())
    if explicit_required_fields:
        for field in fields:
            field["required"] = field.get("field_id") in explicit_required_fields
    min_rows = max(0, int(caption_contract.get("min_rows", 1 if required else 0) or 0))
    if min_rows > 0:
        required = True
    normalized_section = _normalize_slot_id(section_id)
    is_instructional = (
        normalized_section in {"撰寫格式說明", "填表原則"}
        or "格式說明" in normalized_section
    )
    role = "decorative" if is_decorative else ("instructional" if is_instructional else "data")
    # Keep every table in the immutable template inventory for fidelity QA, but
    # only expose actual data-entry tables to the model.  Cover chrome and the
    # template's own writing instructions must remain unchanged.
    writable = bool(fields) and not is_decorative and not is_instructional
    if not writable:
        required = False
        min_rows = 0
    return {
        "table_id": stable,
        "section_id": section_id,
        "title": " / ".join(item for item in headers if item)[:160] or f"表格 {table_index + 1}",
        "headers": headers,
        "fields": fields,
        "layout": "decorative" if is_decorative else ("form" if is_form else "records"),
        "role": role,
        "writable": writable,
        "required": required,
        "min_rows": min_rows,
        "columns": logical_widths[0] if logical_widths else len(header_cells),
        "physical_columns": len(header_cells),
        "has_merged_geometry": has_merged_geometry,
        "has_vertical_merge": has_vertical_merge,
        "rows": max(0, len(rows) - 1),
        "xml_path": _paragraph_xml_path(table),
        "permanent_id": "T" + hashlib.sha256(stable.encode()).hexdigest()[:12].upper(),
    }


def extract_docx_template_schema(data: bytes) -> dict:
    """Inventory sections, tables, fields and stable IDs without changing a template."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    compiled = _compiled_paragraph_locators(root, style_names)
    sections: list[dict] = []
    tables: list[dict] = []
    current_section = "document"
    table_index = 0
    ordered_elements = _ordered_word_body_elements(root)
    if ordered_elements:
        for child in ordered_elements:
            if child.tag == f"{{{WORD_NS}}}p":
                text = _xml_text(child)
                record = compiled.get(_paragraph_xml_path(child), {})
                if text and record and record.get("is_anchor"):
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
    # Tables before the first heading are common in cover pages, document
    # metadata and approval forms.  They previously belonged to the implicit
    # "document" scope but no section contract was emitted, making them
    # impossible for the JSON generation pipeline to produce while final QA
    # still required them.  Materialize that scope as a synthetic section.
    document_tables = [item for item in tables if item.get("section_id") == "document"]
    if document_tables and not any(item.get("section_id") == "document" for item in sections):
        sections.insert(0, {
            "section_id": "document",
            "base_section_id": "document",
            "title": "文件前置內容",
            "source": "document",
            "permanent_id": "S" + hashlib.sha256(b"word/document.xml\0document").hexdigest()[:12].upper(),
            "xml_path": "",
            "collision_resolved": False,
            "synthetic": True,
            "tables": document_tables,
        })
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
        compiled_data, id_repair = repair_docx_nonvisual_ids(data)
        package = validate_docx_package(compiled_data)
        schema = extract_docx_template_schema(compiled_data)
        sections = extract_docx_section_map(compiled_data)
        font_audit = audit_docx_fonts(compiled_data)
        font_substitution = {
            "status": "not_needed",
            "substitutions": {},
            "changed_nodes": 0,
        }
        if font_audit.get("missing_fonts"):
            compiled_data, font_substitution = substitute_unavailable_docx_fonts(
                compiled_data,
                missing_fonts=font_audit.get("missing_fonts", []),
            )
            package = validate_docx_package(compiled_data)
            font_audit = audit_docx_fonts(compiled_data)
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
    if id_repair.get("count"):
        warnings.append(
            f"範本編譯已重新編號 {id_repair['count']} 個重複或無效的繪圖非視覺 ID"
        )
    if not sections:
        warnings.append("範本沒有可辨識的標題、書籤或內容控制項；內容將只能保留於文件末端")
    if duplicates:
        warnings.append("範本包含重複章節 ID：" + "、".join(duplicates))
    if resolved_collisions:
        warnings.append(
            "已將同名章節編譯為永久唯一 ID：" + "、".join(sorted(resolved_collisions))
        )
    if font_substitution.get("substitutions"):
        warnings.append(
            "範本缺少的字型已套用確定性替代："
            + "、".join(
                f"{source}→{target}"
                for source, target in font_substitution["substitutions"].items()
            )
        )
    if font_audit.get("missing_fonts"):
        warnings.append(
            "本機缺少範本字型：" + "、".join(font_audit.get("missing_fonts", []))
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
        "writable_tables": sum(
            1 for item in schema.get("tables", []) if item.get("writable") is True
        ),
        "required_tables": sum(
            1 for item in schema.get("tables", []) if item.get("required") is True
        ),
        "requested_fonts": font_audit.get("requested_fonts", []),
        "missing_fonts": font_audit.get("missing_fonts", []),
        "duplicate_section_ids": duplicates,
        "resolved_section_collisions": resolved_collisions,
        "schema_version": schema.get("version", 1),
        "template_repairs": id_repair,
        "font_substitution": font_substitution,
        # Internal hand-off for request preparation. UI previews deliberately
        # omit this binary field.
        "compiled_data": compiled_data,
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
    bookmark_renames: dict[str, str] = {}
    for section in schema.get("sections", []):
        paragraph = paragraphs_by_path.get(section.get("xml_path", ""))
        if paragraph is None:
            continue
        permanent_id = str(section.get("permanent_id", ""))
        desired_para_id = (permanent_id[-8:] if permanent_id else uuid.uuid4().hex[:8]).upper()
        if paragraph.get(f"{{{WORD_2010_NS}}}paraId") != desired_para_id:
            paragraph.set(f"{{{WORD_2010_NS}}}paraId", desired_para_id)
            changed += 1
        # This bookmark is a persistent locator, not a fuzzy lookup alias.
        # ``--HASH`` distinguishes duplicate headings and must survive the
        # write/extract round trip byte-for-byte.
        bookmark_name = f"BDBU_S_{str(section['section_id']).strip()}"
        existing_bookmark = next(
            (
                item for item in paragraph.findall(f".//{{{WORD_NS}}}bookmarkStart")
                if item.get(f"{{{WORD_NS}}}name", "").startswith("BDBU_S_")
            ),
            None,
        )
        if existing_bookmark is None:
            used_ids = {
                item.get(f"{{{WORD_NS}}}id", "")
                for item in root.findall(f".//{{{WORD_NS}}}bookmarkStart")
            }
            numeric_value = int(hashlib.sha256(bookmark_name.encode()).hexdigest()[:7], 16)
            while str(numeric_value) in used_ids:
                numeric_value += 1
            numeric_id = str(numeric_value)
            start = ET.Element(f"{{{WORD_NS}}}bookmarkStart")
            start.set(f"{{{WORD_NS}}}id", numeric_id)
            start.set(f"{{{WORD_NS}}}name", bookmark_name)
            end = ET.Element(f"{{{WORD_NS}}}bookmarkEnd")
            end.set(f"{{{WORD_NS}}}id", numeric_id)
            paragraph.insert(0, start)
            paragraph.append(end)
            changed += 1
        elif existing_bookmark.get(f"{{{WORD_NS}}}name") != bookmark_name:
            old_name = existing_bookmark.get(f"{{{WORD_NS}}}name", "")
            existing_bookmark.set(f"{{{WORD_NS}}}name", bookmark_name)
            if old_name:
                bookmark_renames[old_name] = bookmark_name
            changed += 1
    if bookmark_renames:
        for hyperlink in root.iter(f"{{{WORD_NS}}}hyperlink"):
            anchor = hyperlink.get(f"{{{WORD_NS}}}anchor", "")
            if anchor in bookmark_renames:
                hyperlink.set(f"{{{WORD_NS}}}anchor", bookmark_renames[anchor])
                changed += 1
        for node in [*root.iter(f"{{{WORD_NS}}}instrText"), *root.iter(f"{{{WORD_NS}}}fldSimple")]:
            attribute = f"{{{WORD_NS}}}instr" if node.tag == f"{{{WORD_NS}}}fldSimple" else None
            value = node.get(attribute, "") if attribute else (node.text or "")
            updated = value
            for old_name, new_name in bookmark_renames.items():
                updated = re.sub(
                    rf"(?<![0-9A-Za-z_]){re.escape(old_name)}(?![0-9A-Za-z_])",
                    new_name,
                    updated,
                )
            if updated != value:
                if attribute:
                    node.set(attribute, updated)
                else:
                    node.text = updated
                changed += 1
    tables_by_path = {
        _paragraph_xml_path(table): table for table in _ordered_word_tables(root)
    }
    for table_schema in schema.get("tables", []):
        table = tables_by_path.get(str(table_schema.get("xml_path") or ""))
        if table is None:
            continue
        properties = table.find(f"{{{WORD_NS}}}tblPr")
        if properties is None:
            properties = ET.Element(f"{{{WORD_NS}}}tblPr")
            table.insert(0, properties)
        caption = properties.find(f"{{{WORD_NS}}}tblCaption")
        if caption is None:
            caption = ET.SubElement(properties, f"{{{WORD_NS}}}tblCaption")
        value = f"BDBU_TABLE:{table_schema['table_id']}"
        existing_contract = _table_caption_contract(table)
        if (
            existing_contract.get("table_id") != table_schema["table_id"]
            and caption.get(f"{{{WORD_NS}}}val") != value
        ):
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
        scope = paragraph
        if locator_type == "content_control":
            scope = next(
                (
                    ancestor for ancestor in paragraph.iterancestors()
                    if ancestor.tag == f"{{{WORD_NS}}}sdt"
                ),
                paragraph,
            )
        scope_path = _paragraph_xml_path(scope)
        records.append({
            "path": _paragraph_xml_path(paragraph),
            "base_section_id": base_id,
            "title": text,
            "source": locator_type or "heading",
            "is_heading": is_heading,
            "scope_path": scope_path,
        })

    scopes_by_id: dict[str, list[str]] = {}
    for record in records:
        base_id = record["base_section_id"]
        scopes_by_id.setdefault(base_id, [])
        if record["scope_path"] not in scopes_by_id[base_id]:
            scopes_by_id[base_id].append(record["scope_path"])
    seen_scopes: set[tuple[str, str]] = set()
    for record in records:
        base_id = record["base_section_id"]
        scope_key = (base_id, record["scope_path"])
        if len(scopes_by_id[base_id]) > 1:
            digest = hashlib.sha256(
                f"word/document.xml\0{record['scope_path']}\0{base_id}".encode("utf-8")
            ).hexdigest()[:8].upper()
            record["section_id"] = f"{base_id}--{digest}"
            record["collision_resolved"] = True
        else:
            record["section_id"] = base_id
            record["collision_resolved"] = False
        record["is_anchor"] = scope_key not in seen_scopes
        seen_scopes.add(scope_key)
        record["permanent_id"] = "S" + hashlib.sha256(
            f"word/document.xml\0{record['scope_path']}".encode("utf-8")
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
        if record.get("is_anchor")
    ][:max_sections]
    schema = extract_docx_template_schema(data)
    existing_ids = {item.get("section_id") for item in sections}
    for contract in schema.get("sections", []):
        if contract.get("synthetic") and contract.get("section_id") not in existing_ids:
            sections.insert(0, {
                "section_id": contract["section_id"],
                "base_section_id": contract.get("base_section_id", contract["section_id"]),
                "title": contract.get("title", "文件前置內容"),
                "source": contract.get("source", "document"),
                "permanent_id": contract.get("permanent_id", ""),
                "xml_path": contract.get("xml_path", ""),
                "collision_resolved": False,
                "synthetic": True,
            })
            existing_ids.add(contract["section_id"])
    tables_by_section: dict[str, list[dict]] = {}
    for table in schema.get("tables", []):
        tables_by_section.setdefault(table.get("section_id", "document"), []).append(table)
    for section in sections:
        section["tables"] = tables_by_section.get(section["section_id"], [])
    return sections


def extract_docx_position_map(data: bytes, template_schema: dict | None = None) -> dict:
    """Extract text by compiled section and immutable table contracts.

    A filled form is not a template: once its blank value cells contain generated
    text, inferring the contract again can reclassify it as a records table and
    derive field IDs from the generated values.  Callers that possess the
    pre-write schema must pass it here so row/field identity remains stable.
    ``BDBU_TABLE`` captions identify every output occurrence, including cloned
    form instances; XML paths are retained only as a legacy fallback.
    """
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
            if record and (
                record.get("is_heading")
                or (record.get("is_anchor") and record.get("source") in {"content_control", "bookmark"})
            ):
                current_section = record["section_id"]
            sections.setdefault(current_section, []).append(text)

    schema = template_schema if template_schema is not None else extract_docx_template_schema(data)
    ordered_tables = _ordered_word_tables(root)
    tables_by_path = {_paragraph_xml_path(table): table for table in ordered_tables}
    tables_by_caption: dict[str, list[ET._Element]] = {}
    for table in ordered_tables:
        caption_id = _table_caption_id(table)
        if caption_id:
            tables_by_caption.setdefault(caption_id, []).append(table)
    table_texts: dict[str, list[str]] = {}
    table_cells: dict[str, list[dict]] = {}
    for contract in schema.get("tables", []):
        table_id = str(contract["table_id"])
        matched_tables = list(tables_by_caption.get(table_id, []))
        if not matched_tables:
            legacy = tables_by_path.get(str(contract.get("xml_path") or ""))
            if legacy is not None:
                matched_tables = [legacy]
        if not matched_tables:
            continue
        cells = table_cells.setdefault(table_id, [])
        record_offset = 0
        contract_texts: list[str] = []
        for occurrence, table in enumerate(matched_tables):
            rows = _table_rows(table)
            text = "\n".join(
                value for value in (_xml_text(cell).strip() for row in rows for cell in row) if value
            )
            if text:
                contract_texts.append(text)
            if contract.get("layout") == "form":
                for field in contract.get("fields", []):
                    row_index = int(field.get("row", 0))
                    column = int(field.get("column", 0))
                    value = (
                        _xml_text(rows[row_index][column]).strip()
                        if row_index < len(rows) and column < len(rows[row_index]) else ""
                    )
                    cells.append({
                        "occurrence": occurrence,
                        "record_index": occurrence,
                        "row": row_index,
                        "column": column,
                        "field_id": str(field.get("field_id") or ""),
                        "text": value,
                    })
            else:
                for local_record_index, row in enumerate(rows[1:]):
                    for field_index, field in enumerate(contract.get("fields", [])):
                        grid_column = int(field.get("grid_column", field.get("column", field_index)))
                        cell = _cell_for_grid_column(row, grid_column)
                        cells.append({
                            "occurrence": occurrence,
                            "record_index": record_offset + local_record_index,
                            "row": local_record_index + 1,
                            "column": grid_column,
                            "field_id": str(field.get("field_id") or f"column_{field_index + 1}"),
                            "text": _xml_text(cell).strip() if cell is not None else "",
                        })
                record_offset += max(0, len(rows) - 1)
        table_texts.setdefault(table_id, []).extend(contract_texts)
        section_id = contract.get("section_id", "document")
        if contract_texts:
            sections.setdefault(section_id, []).extend(contract_texts)
    return {
        "sections": {key: "\n".join(values) for key, values in sections.items()},
        "tables": {key: "\n".join(values) for key, values in table_texts.items()},
        "table_cells": table_cells,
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


def _normalize_written_body_format(paragraph: ET._Element) -> bool:
    """Fix display formatting inherited by long body text, preserving all text.

    Only call for generated body slots; headings and untouched template content
    retain their formatting. Section breaks, bookmarks and run structure stay.
    """
    text = _xml_text(paragraph)
    changed = False
    if len(text) >= 40 and _direct_font_points(paragraph) > 16:
        for tag in ("sz", "szCs"):
            for size in paragraph.findall(f".//{{{WORD_NS}}}rPr/{{{WORD_NS}}}{tag}"):
                try:
                    if int(size.get(f"{{{WORD_NS}}}val", "0")) > 32:
                        size.set(f"{{{WORD_NS}}}val", "24")
                        changed = True
                except ValueError:
                    continue
    alignment = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}jc")
    if len(text) >= 80 and alignment is not None and alignment.get(f"{{{WORD_NS}}}val") in {"center", "right"}:
        alignment.set(f"{{{WORD_NS}}}val", "left")
        changed = True
    return changed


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


def _cell_writable_paragraphs(cell: ET._Element) -> list[ET._Element]:
    """Return paragraphs owned by this cell, including run/block SDTs.

    Paragraphs inside a nested table belong to that nested table and must not be
    cleared when the outer cell is populated.
    """
    paragraphs: list[ET._Element] = []
    for paragraph in cell.iter(f"{{{WORD_NS}}}p"):
        ancestors = list(paragraph.iterancestors())
        nearest_cell = next(
            (ancestor for ancestor in ancestors if ancestor.tag == f"{{{WORD_NS}}}tc"),
            None,
        )
        if nearest_cell is not cell:
            continue
        cell_position = ancestors.index(cell)
        if any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in ancestors[:cell_position]):
            continue
        paragraphs.append(paragraph)
    return paragraphs


def _replace_cell_paragraph_text(paragraph: ET._Element, value: str) -> None:
    prototype_run = next(iter(paragraph.iter(f"{{{WORD_NS}}}r")), None)
    prototype_properties = None
    if prototype_run is not None:
        run_properties = prototype_run.find(f"{{{WORD_NS}}}rPr")
        if run_properties is not None:
            prototype_properties = deepcopy(run_properties)
    direct_sdt = next(
        (child for child in paragraph if child.tag == f"{{{WORD_NS}}}sdt"),
        None,
    )
    controls = ([direct_sdt] if direct_sdt is not None else []) + [
        ancestor for ancestor in paragraph.iterancestors()
        if ancestor.tag == f"{{{WORD_NS}}}sdt"
    ]
    for control in controls:
        properties = control.find(f"{{{WORD_NS}}}sdtPr")
        if properties is None:
            continue
        # Word can refresh a data-bound content control from customXml when the
        # file opens, silently replacing the text just written here.  Generated
        # output is deliberately detached from that source binding while the
        # control's tag/alias/style remain intact.
        for tag in ("dataBinding", "showingPlcHdr"):
            element = properties.find(f"{{{WORD_NS}}}{tag}")
            if element is not None:
                properties.remove(element)
    preserved = {
        f"{{{WORD_NS}}}pPr",
        f"{{{WORD_NS}}}bookmarkStart",
        f"{{{WORD_NS}}}bookmarkEnd",
        f"{{{WORD_NS}}}commentRangeStart",
        f"{{{WORD_NS}}}commentRangeEnd",
    }
    for child in list(paragraph):
        if child.tag not in preserved and child is not direct_sdt:
            paragraph.remove(child)
    run = ET.Element(f"{{{WORD_NS}}}r")
    if prototype_properties is not None:
        run.append(prototype_properties)
    _remove_instruction_blue(run)
    if value:
        text = ET.SubElement(run, f"{{{WORD_NS}}}t")
        text.text = value
        if value[:1].isspace() or value[-1:].isspace():
            text.set(XML_SPACE, "preserve")
    if direct_sdt is not None:
        content = direct_sdt.find(f"{{{WORD_NS}}}sdtContent")
        if content is None:
            content = ET.SubElement(direct_sdt, f"{{{WORD_NS}}}sdtContent")
        for child in list(content):
            content.remove(child)
        content.append(run)
        return
    if not value:
        return
    bookmark_end = next(
        (child for child in paragraph if child.tag == f"{{{WORD_NS}}}bookmarkEnd"),
        None,
    )
    if bookmark_end is None:
        paragraph.append(run)
    else:
        bookmark_end.addprevious(run)


def _set_cell_text(cell: ET._Element, value: str) -> int:
    paragraphs = _cell_writable_paragraphs(cell)
    if not paragraphs:
        paragraph = ET.Element(f"{{{WORD_NS}}}p")
        # Keep the required trailing cell paragraph after any nested table.
        cell.append(paragraph)
        paragraphs = [paragraph]
    lines = value.replace("\r\n", "\n").split("\n") or [""]
    while len(paragraphs) < len(lines):
        clone = _new_word_paragraph_like(paragraphs[-1], "")
        paragraphs[-1].addnext(clone)
        paragraphs.append(clone)
    before = ["".join(node.text or "" for node in item.iter(f"{{{WORD_NS}}}t")) for item in paragraphs]
    for index, paragraph in enumerate(paragraphs):
        _replace_cell_paragraph_text(paragraph, lines[index] if index < len(lines) else "")
    return int(before != [*lines, *([""] * max(0, len(paragraphs) - len(lines)))])


def _clone_ooxml_state(root: ET._Element) -> dict:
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
    for element in root.iter():
        if ET.QName(element).localname != "cNvPr" or element.get("id") is None:
            continue
        try:
            numeric_values.append(int(element.get("id", "0")))
        except ValueError:
            continue
    return {
        "next_numeric": max(numeric_values or [0]) + 1,
        "next_table_clone": 1,
        "table_ids": {
            _table_caption_id(table)
            for table in _ordered_word_tables(root)
            if _table_caption_id(table)
        },
    }


def _reassign_cloned_ooxml_ids(clone: ET._Element, state: dict) -> None:
    """Prevent duplicate Word IDs when a template table is repeated."""
    starts_by_id: dict[str, list[ET._Element]] = {}
    ends_by_id: dict[str, list[ET._Element]] = {}
    for start in clone.iter(f"{{{WORD_NS}}}bookmarkStart"):
        starts_by_id.setdefault(start.get(f"{{{WORD_NS}}}id", ""), []).append(start)
    for end in clone.iter(f"{{{WORD_NS}}}bookmarkEnd"):
        ends_by_id.setdefault(end.get(f"{{{WORD_NS}}}id", ""), []).append(end)
    bookmark_names: dict[str, str] = {}
    for old in set(starts_by_id) | set(ends_by_id):
        starts = starts_by_id.get(old, [])
        ends = ends_by_id.get(old, [])
        pair_count = min(len(starts), len(ends))
        for start, end in zip(starts[:pair_count], ends[:pair_count]):
            new = str(state["next_numeric"])
            state["next_numeric"] += 1
            start.set(f"{{{WORD_NS}}}id", new)
            end.set(f"{{{WORD_NS}}}id", new)
            name = start.get(f"{{{WORD_NS}}}name")
            if name and not name.startswith("_"):
                renamed = f"{name}_{new}"
                start.set(f"{{{WORD_NS}}}name", renamed)
                bookmark_names[name] = renamed
        # A bookmark can cross the cloned row/table boundary.  Dropping the
        # lone marker made internal REF fields and hyperlinks silently jump to
        # the original record.  Close/open a zero-width local bookmark instead
        # so the clone remains structurally valid and every internal reference
        # has a clone-owned target.
        for start in starts[pair_count:]:
            new = str(state["next_numeric"])
            state["next_numeric"] += 1
            start.set(f"{{{WORD_NS}}}id", new)
            name = start.get(f"{{{WORD_NS}}}name")
            if name and not name.startswith("_"):
                renamed = f"{name}_{new}"
                start.set(f"{{{WORD_NS}}}name", renamed)
                bookmark_names[name] = renamed
            end = ET.Element(f"{{{WORD_NS}}}bookmarkEnd")
            end.set(f"{{{WORD_NS}}}id", new)
            start.addnext(end)
        for end in ends[pair_count:]:
            new = str(state["next_numeric"])
            state["next_numeric"] += 1
            end.set(f"{{{WORD_NS}}}id", new)
            start = ET.Element(f"{{{WORD_NS}}}bookmarkStart")
            start.set(f"{{{WORD_NS}}}id", new)
            start.set(f"{{{WORD_NS}}}name", f"_BDBU_CLONE_{new}")
            end.addprevious(start)

    for properties in clone.iter(f"{{{WORD_NS}}}sdtPr"):
        identifier = properties.find(f"{{{WORD_NS}}}id")
        if identifier is None:
            identifier = ET.SubElement(properties, f"{{{WORD_NS}}}id")
        identifier.set(f"{{{WORD_NS}}}val", str(state["next_numeric"]))
        state["next_numeric"] += 1
    for element in clone.iter():
        if ET.QName(element).localname not in {"docPr", "cNvPr"} or element.get("id") is None:
            continue
        element.set("id", str(state["next_numeric"]))
        state["next_numeric"] += 1

    for paragraph in clone.iter(f"{{{WORD_NS}}}p"):
        paragraph.set(f"{{{WORD_2010_NS}}}paraId", uuid.uuid4().hex[:8].upper())
        paragraph.set(f"{{{WORD_2010_NS}}}textId", uuid.uuid4().hex[:8].upper())

    # Bookmark names are referenced separately by hyperlinks and REF-family
    # fields. Renaming only bookmarkStart leaves a structurally valid package
    # whose cloned cross-references silently jump to the original record.
    for hyperlink in clone.iter(f"{{{WORD_NS}}}hyperlink"):
        anchor = hyperlink.get(f"{{{WORD_NS}}}anchor", "")
        if anchor in bookmark_names:
            hyperlink.set(f"{{{WORD_NS}}}anchor", bookmark_names[anchor])
    instruction_nodes = [
        *clone.iter(f"{{{WORD_NS}}}instrText"),
        *clone.iter(f"{{{WORD_NS}}}fldSimple"),
    ]
    for node in instruction_nodes:
        attribute = f"{{{WORD_NS}}}instr" if node.tag == f"{{{WORD_NS}}}fldSimple" else None
        value = node.get(attribute, "") if attribute else (node.text or "")
        updated = value
        for old_name, new_name in bookmark_names.items():
            updated = re.sub(
                rf"(?<![0-9A-Za-z_]){re.escape(old_name)}(?![0-9A-Za-z_])",
                new_name,
                updated,
            )
        if updated != value:
            if attribute:
                node.set(attribute, updated)
            else:
                node.text = updated

    # A repeated outer form may contain a nested table. The outer caption stays
    # identical so occurrences remain part of one contract; nested captions must
    # be unique or later schema/round-trip lookup becomes ambiguous.
    nested_tables = list(clone.iter(f"{{{WORD_NS}}}tbl"))
    if clone.tag == f"{{{WORD_NS}}}tbl" and nested_tables and nested_tables[0] is clone:
        nested_tables = nested_tables[1:]
    for nested in nested_tables:
        caption = nested.find(f"{{{WORD_NS}}}tblPr/{{{WORD_NS}}}tblCaption")
        value = "" if caption is None else caption.get(f"{{{WORD_NS}}}val", "")
        if not value.startswith("BDBU_TABLE:"):
            continue
        table_id = value.removeprefix("BDBU_TABLE:").split(";", 1)[0].split("|", 1)[0]
        suffix = state["next_table_clone"]
        candidate = f"{table_id}__clone_{suffix}"
        while candidate in state["table_ids"]:
            suffix += 1
            candidate = f"{table_id}__clone_{suffix}"
        state["next_table_clone"] = suffix + 1
        state["table_ids"].add(candidate)
        caption.set(
            f"{{{WORD_NS}}}val",
            value.replace(f"BDBU_TABLE:{table_id}", f"BDBU_TABLE:{candidate}", 1),
        )


def _resolve_table_schema(requested_id: str, schemas: list[dict]) -> dict | None:
    requested = str(requested_id).strip()
    exact = [item for item in schemas if str(item.get("table_id") or "").strip() == requested]
    if len(exact) == 1:
        return exact[0]
    normalized = _normalize_slot_id(requested_id)
    aliases = [item for item in schemas if _normalize_slot_id(item["table_id"]) == normalized]
    if len(aliases) == 1:
        return aliases[0]
    section_matches = [item for item in schemas if _normalize_slot_id(item.get("section_id", "")) == normalized]
    return section_matches[0] if len(section_matches) == 1 else None


def _table_content_signature(table: ET._Element) -> str:
    values = [normalize_document_text(_xml_text(cell)) for row in _table_rows(table) for cell in row]
    return hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()


def _section_properties_for_element(
    root: ET._Element, element: ET._Element | None = None,
) -> ET._Element | None:
    sections = [
        item for item in root.findall(f".//{{{WORD_NS}}}sectPr")
        if not any(ancestor.tag == f"{{{WORD_NS}}}tbl" for ancestor in item.iterancestors())
    ]
    if not sections:
        return None
    if element is None:
        return sections[-1]
    order = {id(item): index for index, item in enumerate(root.iter())}
    element_position = order.get(id(element), -1)
    return next(
        (item for item in sections if order.get(id(item), -1) > element_position),
        sections[-1],
    )


def _usable_page_width(root: ET._Element, element: ET._Element | None = None) -> int:
    # In WordprocessingML, the first sectPr following a body element describes
    # that element's section. Using only the final sectPr shrank landscape tables
    # in earlier portrait sections.
    section = _section_properties_for_element(root, element)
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


def _usable_table_width(root: ET._Element, table: ET._Element) -> int:
    parent_cell = next(
        (ancestor for ancestor in table.iterancestors() if ancestor.tag == f"{{{WORD_NS}}}tc"),
        None,
    )
    if parent_cell is not None:
        width = parent_cell.find(f"{{{WORD_NS}}}tcPr/{{{WORD_NS}}}tcW")
        if width is not None and width.get(f"{{{WORD_NS}}}type", "dxa") == "dxa":
            try:
                value = int(width.get(f"{{{WORD_NS}}}w", "0"))
                if value > 0:
                    return value
            except ValueError:
                pass
    return _usable_page_width(root, table)


def _enable_repeating_table_header(table: ET._Element) -> bool:
    """Repeat a records-table header after automatic Word page breaks."""
    rows = table.findall(f"{{{WORD_NS}}}tr")
    if len(rows) < 2:
        return False
    first = rows[0]
    properties = first.find(f"{{{WORD_NS}}}trPr")
    if properties is None:
        properties = ET.Element(f"{{{WORD_NS}}}trPr")
        first.insert(0, properties)
    marker = properties.find(f"{{{WORD_NS}}}tblHeader")
    if marker is None:
        marker = ET.SubElement(properties, f"{{{WORD_NS}}}tblHeader")
    marker.set(f"{{{WORD_NS}}}val", "1")
    return True


def _normalize_table_geometry(
    table: ET._Element,
    usable_width: int,
    *,
    preserve_template_geometry: bool = False,
) -> dict:
    grid_columns = table.findall(f"{{{WORD_NS}}}tblGrid/{{{WORD_NS}}}gridCol")
    widths: list[int] = []
    for column in grid_columns:
        try:
            widths.append(int(column.get(f"{{{WORD_NS}}}w", "0")))
        except ValueError:
            widths.append(0)
    total = sum(widths)
    if preserve_template_geometry:
        return {
            "changed": False,
            "before_width": total,
            "after_width": total,
            "usable_width": usable_width,
            "skipped": "preserve_template_geometry",
        }
    if not widths or total <= usable_width or total <= 0:
        return {"changed": False, "before_width": total, "after_width": total, "usable_width": usable_width}
    minimum = min(240, max(1, usable_width // max(1, len(widths))))
    scaled = [max(minimum, round(value * usable_width / total)) for value in widths]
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
    elements_by_path = {
        _paragraph_xml_path(table): table for table in _ordered_word_tables(root)
    }
    schemas = schema.get("tables", [])
    clone_state = _clone_ooxml_state(root)
    audit = {
        "requested_tables": len(generated_tables), "matched_tables": 0,
        "written_rows": 0, "inserted_rows": 0, "written_cells": 0,
        "inserted_tables": 0,
        "unmatched_tables": [], "unmatched_fields": [], "strategy_omitted_rows": 0,
        "blank_requested_tables": [], "optional_blank_tables": [],
        "unchanged_requested_tables": [], "verified_unchanged_tables": [],
        "changed_tables": [], "written_nonempty_cells": 0, "geometry": [],
        "repeating_header_tables": [],
        "missing_required_fields": [], "min_rows_failures": [],
        "row_width_mismatches": [], "duplicate_headers": [],
    }
    for generated in generated_tables:
        requested_table_id = generated.get("table_id", "")
        target = _resolve_table_schema(requested_table_id, schemas)
        if target is None:
            audit["unmatched_tables"].append(requested_table_id)
            continue
        incoming_rows_all = list(generated.get("rows", []))
        audit["row_width_mismatches"].extend(
            {"table_id": target["table_id"], **item}
            for item in generated.get("row_width_mismatches", [])
        )
        audit["duplicate_headers"].extend(
            {"table_id": target["table_id"], "field": item}
            for item in generated.get("duplicate_headers", [])
        )
        if not any(
            normalize_document_text(value)
            for incoming in incoming_rows_all
            for value in incoming.values()
        ):
            destination = (
                "blank_requested_tables" if target.get("required")
                else "optional_blank_tables"
            )
            audit[destination].append(target["table_id"])
            continue
        table = elements_by_path.get(str(target.get("xml_path") or ""))
        if table is None:
            audit["unmatched_tables"].append(generated.get("table_id", ""))
            continue
        usable_width = _usable_table_width(root, table)
        required_fields = {
            str(item.get("field_id") or "")
            for item in target.get("fields", []) if item.get("required")
        }
        nonempty_rows = 0
        for row_index, incoming in enumerate(incoming_rows_all):
            resolved_values: dict[str, str] = {}
            for incoming_field, value in incoming.items():
                resolved_values[_semantic_field_id(incoming_field)] = normalize_document_text(value)
            if any(resolved_values.values()):
                nonempty_rows += 1
            for field_id in sorted(required_fields):
                if not resolved_values.get(field_id):
                    audit["missing_required_fields"].append({
                        "table_id": target["table_id"],
                        "row": row_index,
                        "field": field_id,
                    })
        min_rows = max(0, int(target.get("min_rows", 0) or 0))
        if nonempty_rows < min_rows:
            audit["min_rows_failures"].append({
                "table_id": target["table_id"],
                "required": min_rows,
                "actual": nonempty_rows,
            })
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
            form_instances: list[ET._Element] = []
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
                form_instances.append(current_table)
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
            changed_instance = any(
                _table_content_signature(instance) != before_signature for instance in form_instances
            )
            if not changed_instance:
                # Writing an application-owned value that is already present
                # is an idempotent success, not evidence that the table was
                # skipped.  Cell/round-trip QA below still verifies the exact
                # requested values at their contracted coordinates.
                audit["verified_unchanged_tables"].append(target["table_id"])
            else:
                audit["changed_tables"].append(target["table_id"])
            for occurrence, instance in enumerate(form_instances):
                instance_changed = (
                    occurrence > 0 or _table_content_signature(instance) != before_signature
                )
                audit["geometry"].append({
                    "table_id": target["table_id"],
                    "occurrence": occurrence,
                    **(
                        _normalize_table_geometry(
                            instance, usable_width, preserve_template_geometry=True
                        )
                        if instance_changed
                        else {"changed": False, "skipped": "table_content_unchanged", "usable_width": usable_width}
                    ),
                })
            continue
        field_targets = {item["field_id"]: item for item in fields}
        normalized_field_targets = {
            _normalize_slot_id(item["field_id"]): item for item in fields
        }
        title_targets = {_normalize_slot_id(item["title"]): item for item in fields}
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
            _reassign_cloned_ooxml_ids(cloned, clone_state)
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
                field = field_targets.get(semantic) or normalized_field_targets.get(normalized) or title_targets.get(normalized)
                grid_column = None if field is None else int(field.get("grid_column", field.get("column", 0)))
                cell = None if grid_column is None else _cell_for_grid_column(cells, grid_column)
                if cell is None:
                    audit["unmatched_fields"].append({"table_id": target["table_id"], "field": incoming_field})
                    continue
                audit["written_cells"] += _set_cell_text(cell, cleaned_value)
                audit["written_nonempty_cells"] += 1
                wrote_row = True
            if wrote_row:
                audit["written_rows"] += 1
        audit["matched_tables"] += 1
        after_signature = _table_content_signature(table)
        if after_signature == before_signature:
            audit["verified_unchanged_tables"].append(target["table_id"])
        else:
            audit["changed_tables"].append(target["table_id"])
        if _enable_repeating_table_header(table):
            audit["repeating_header_tables"].append(target["table_id"])
        audit["geometry"].append({
            "table_id": target["table_id"],
            **(
                _normalize_table_geometry(
                    table, usable_width, preserve_template_geometry=True
                )
                if after_signature != before_signature
                else {"changed": False, "skipped": "table_content_unchanged", "usable_width": usable_width}
            ),
        })
    audit["required_failures"] = sorted(set(
        audit["unmatched_tables"]
        + audit["blank_requested_tables"]
        + [item["table_id"] for item in audit["unmatched_fields"]]
        + [item["table_id"] for item in audit["missing_required_fields"]]
        + [item["table_id"] for item in audit["min_rows_failures"]]
        + [item["table_id"] for item in audit["row_width_mismatches"]]
        + [item["table_id"] for item in audit["duplicate_headers"]]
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
        # Cover/approval paragraphs before the first heading belong to the
        # synthetic ``document`` section used by front-matter table contracts.
        current_section = "document"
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
        if not paragraph_slots and structured_blocks:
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

        normalized_section_targets: dict[str, set[str]] = {}
        for section_id, _kind in section_slots:
            normalized_section_targets.setdefault(_normalize_slot_id(section_id), set()).add(section_id)

        def resolve_section_target(value: str) -> str:
            if any(section_id == value for section_id, _kind in section_slots):
                return value
            candidates = normalized_section_targets.get(_normalize_slot_id(value), set())
            return next(iter(candidates)) if len(candidates) == 1 else value

        for item in structured_blocks:
            if item.get("explicit_target") and item.get("section_id"):
                item["section_id"] = resolve_section_target(str(item["section_id"]))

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
        omitted_targeted_blocks += len(table_audit.get("missing_required_fields", []))
        omitted_targeted_blocks += len(table_audit.get("min_rows_failures", []))
        omitted_targeted_blocks += len(table_audit.get("row_width_mismatches", []))
        omitted_targeted_blocks += len(table_audit.get("duplicate_headers", []))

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
        normalized_body_slots = 0
        for slot in paragraph_slots:
            if id(slot) not in assignments:
                continue
            changed_nodes += _set_word_text(slot["nodes"], assignments[id(slot)])
            if slot["kind"] == "body":
                normalized_body_slots += int(_normalize_written_body_format(slot["paragraph"]))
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
        "normalized_body_slots": normalized_body_slots,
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


def substitute_unavailable_docx_fonts(
    data: bytes,
    *,
    missing_fonts: Iterable[str] | None = None,
) -> tuple[bytes, dict]:
    """Replace unavailable explicit Word fonts in the compiled template copy.

    The source upload is never modified. Applying the mapping during template
    compilation makes DOCX preview and PDF conversion use the same installed
    typeface instead of relying on platform-specific implicit substitution.
    """
    audit = audit_docx_fonts(data)
    missing = list(dict.fromkeys(
        str(item).strip()
        for item in (missing_fonts if missing_fonts is not None else audit.get("missing_fonts", []))
        if str(item).strip()
    ))
    installed = _installed_font_names()

    def installed_name(candidates: Iterable[str]) -> str:
        return next(
            (candidate for candidate in candidates if candidate.casefold() in installed),
            "",
        )

    substitutions: dict[str, str] = {}
    for font in missing:
        folded = font.casefold()
        # Keep unknown fonts as an explicit preflight warning. Blindly changing
        # every unavailable family silently mutates customer templates. These
        # are verified Traditional-Chinese aliases used by the BDBU templates.
        if ("華康" in font and "隸" in font) or folded in {"dflishu", "dflishu-sb"}:
            candidates = ["DFKai-SB", "Microsoft JhengHei", "Noto Sans CJK TC"]
        elif ("華康" in font and "楷" in font) or folded in {"dfkai", "dfkai-sb"}:
            candidates = ["DFKai-SB", "Microsoft JhengHei", "Noto Sans CJK TC"]
        else:
            continue
        replacement = installed_name(candidates)
        if replacement:
            substitutions[font] = replacement
    if not substitutions:
        return data, {
            "status": "unavailable",
            "substitutions": {},
            "unresolved_fonts": missing,
            "changed_nodes": 0,
        }

    lookup = {source.casefold(): target for source, target in substitutions.items()}
    source = BytesIO(data)
    output = BytesIO()
    changed_nodes = 0
    changed_parts: list[str] = []
    with zipfile.ZipFile(source, "r") as zin, zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            payload = zin.read(item.filename)
            if item.filename.startswith("word/") and item.filename.endswith(".xml"):
                try:
                    root = ET.fromstring(payload)
                    part_changes = 0
                    for fonts in root.iter(f"{{{WORD_NS}}}rFonts"):
                        for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
                            key = f"{{{WORD_NS}}}{attribute}"
                            current = str(fonts.get(key) or "")
                            replacement = lookup.get(current.casefold())
                            if replacement and replacement != current:
                                fonts.set(key, replacement)
                                part_changes += 1
                    if part_changes:
                        payload = ET.tostring(root, encoding="utf-8", xml_declaration=True)
                        changed_nodes += part_changes
                        changed_parts.append(item.filename)
                except ET.XMLSyntaxError:
                    pass
            zout.writestr(item, payload)
    result = output.getvalue()
    unresolved = audit_docx_fonts(result).get("missing_fonts", [])
    return result, {
        "status": "pass" if not unresolved else "warning",
        "substitutions": substitutions,
        "unresolved_fonts": unresolved,
        "changed_nodes": changed_nodes,
        "changed_parts": changed_parts,
    }


def audit_docx_layout(data: bytes, *, reference_data: bytes | None = None) -> dict:
    """Detect newly introduced structural outliers that commonly produce Word reflow."""
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
        style_names = _docx_style_names(archive)
    usable_width = _usable_page_width(root)
    oversized_body: list[dict] = []
    centered_long_text: list[dict] = []
    unbreakable_body: list[dict] = []
    abnormal_indents: list[dict] = []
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
        # CJK prose can wrap between characters without spaces; only flag long
        # Latin/code-like tokens that Word genuinely cannot break naturally.
        longest_token = max(
            (len(token) for token in re.findall(r"[A-Za-z0-9_./+=:@%-]+", text)),
            default=0,
        )
        if longest_token >= 120:
            unbreakable_body.append({"paragraph": index, "longest_token": longest_token, "preview": text[:80]})
        indentation = paragraph.find(f"{{{WORD_NS}}}pPr/{{{WORD_NS}}}ind")
        if indentation is not None:
            try:
                left = int(indentation.get(f"{{{WORD_NS}}}left", "0") or 0)
                right = int(indentation.get(f"{{{WORD_NS}}}right", "0") or 0)
            except ValueError:
                left = right = 0
            paragraph_width = _usable_page_width(root, paragraph)
            if left < 0 or right < 0 or left + right > int(paragraph_width * 0.85):
                abnormal_indents.append({
                    "paragraph": index, "left": left, "right": right, "preview": text[:80],
                })
    overwide_tables: list[dict] = []
    clipped_table_rows: list[dict] = []
    for index, table in enumerate(_ordered_word_tables(root), 1):
        table_usable_width = _usable_table_width(root, table)
        width = sum(
            int(column.get(f"{{{WORD_NS}}}w", "0"))
            for column in table.findall(f"{{{WORD_NS}}}tblGrid/{{{WORD_NS}}}gridCol")
            if column.get(f"{{{WORD_NS}}}w", "0").isdigit()
        )
        if width > table_usable_width + 20:
            overwide_tables.append({"table": index, "width": width, "usable_width": table_usable_width})
        for row_index, row in enumerate(table.findall(f"{{{WORD_NS}}}tr"), 1):
            height = row.find(f"{{{WORD_NS}}}trPr/{{{WORD_NS}}}trHeight")
            if height is None or height.get(f"{{{WORD_NS}}}hRule", "") != "exact":
                continue
            try:
                exact_height = int(height.get(f"{{{WORD_NS}}}val", "0") or 0)
            except ValueError:
                exact_height = 0
            paragraphs = list(row.iter(f"{{{WORD_NS}}}p"))
            row_text = _xml_text(row)
            if exact_height and (len(paragraphs) > 1 or len(row_text) >= 60) and exact_height < 480:
                clipped_table_rows.append({
                    "table": index, "row": row_index, "height": exact_height,
                    "paragraphs": len(paragraphs), "preview": row_text[:80],
                })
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
        "unbreakable_body_paragraphs": max(
            0, len(unbreakable_body) - len((baseline or {}).get("unbreakable_body_paragraphs", []))
        ),
        "abnormal_indents": max(0, len(abnormal_indents) - len((baseline or {}).get("abnormal_indents", []))),
        "clipped_table_rows": max(
            0, len(clipped_table_rows) - len((baseline or {}).get("clipped_table_rows", []))
        ),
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
        "unbreakable_body_paragraphs": unbreakable_body,
        "abnormal_indents": abnormal_indents,
        "clipped_table_rows": clipped_table_rows,
        "leaked_knowledge_ids": leaked_knowledge_ids,
        "usable_width": usable_width,
        "new_outlier_counts": new_counts,
        "baseline_counts": None if baseline is None else {
            "oversized_body_paragraphs": len(baseline.get("oversized_body_paragraphs", [])),
            "centered_long_paragraphs": len(baseline.get("centered_long_paragraphs", [])),
            "overwide_tables": len(baseline.get("overwide_tables", [])),
            "unbreakable_body_paragraphs": len(baseline.get("unbreakable_body_paragraphs", [])),
            "abnormal_indents": len(baseline.get("abnormal_indents", [])),
            "clipped_table_rows": len(baseline.get("clipped_table_rows", [])),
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
        _table_caption_id(table) for table in _ordered_word_tables(root) if _table_caption_id(table)
    }
    expected_section_markers = {}
    for item in expected_schema.get("sections", []):
        if item.get("synthetic") and not item.get("xml_path"):
            # The synthetic front-matter scope is anchored by its tables; it
            # intentionally has no paragraph/bookmark to overwrite.
            continue
        marker = str(item["section_id"]).strip()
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
        try:
            completed = run_office_process(
                _tool_command(pdftoppm, ["-png", "-r", "120", str(pdf_path), str(prefix)]),
                timeout=180,
            )
        except OfficeWorkerTimeout as exc:
            result.update(status="pdf_only", message=f"PDF 已產生，但頁面 PNG 渲染逾時：{exc}")
            return result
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
                    with office_capacity(timeout=300) as capacity:
                        completed = run_office_process(
                            [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script), str(source), str(target)],
                            timeout=180,
                        )
                    attempts.append({
                        "engine": "microsoft_word",
                        "returncode": completed.returncode,
                        **capacity,
                    })
                    if completed.returncode == 0 and target.is_file() and target.stat().st_size:
                        return target.read_bytes(), {"engine": "microsoft_word", "attempts": attempts}
                except (OSError, OfficeWorkerTimeout) as exc:
                    attempts.append({"engine": "microsoft_word", "error": str(exc)})

        soffice = _find_tool("soffice", [
            "C:/Program Files/LibreOffice/program/soffice.exe",
            "C:/Program Files (x86)/LibreOffice/program/soffice.exe",
            "/Applications/LibreOffice.app/Contents/MacOS/soffice",
        ]) or shutil.which("libreoffice")
        if not soffice:
            raise RuntimeError(f"No DOCX-to-PDF engine is available: {attempts}")
        profile = temp / f"lo_profile_{uuid.uuid4().hex}"
        with office_capacity(timeout=300) as capacity:
            completed = run_office_process(
                _tool_command(
                    soffice,
                    ["--headless", f"-env:UserInstallation={profile.as_uri()}", "--convert-to", "pdf", "--outdir", str(temp), str(source)],
                ),
                timeout=180,
            )
        attempts.append({"engine": "libreoffice", "returncode": completed.returncode, **capacity})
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
