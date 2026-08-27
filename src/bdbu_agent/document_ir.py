"""Typed intermediate representation for deterministic document production.

Model-authored Markdown is an input format only.  Writers and QA consume this
module's typed representation so parsing, normalization and completeness share
one contract.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


IR_SCHEMA_VERSION = 2
_SECTION_RE = re.compile(r"\[\[SECTION:([^\]]+)\]\]", re.IGNORECASE)
_TABLE_RE = re.compile(r"\[\[TABLE:([^\]]+)\]\]", re.IGNORECASE)
_IMAGE_RE = re.compile(r"\[\[IMAGE:([^|\]]+)\|([^|\]]+)\|([^\]]*)\]\]", re.IGNORECASE)
_CITATION_RE = re.compile(
    r"\s*\[K[0-9A-F]{12}(?:\s*[,，;；]\s*K[0-9A-F]{12})*\]", re.IGNORECASE
)
_INCOMPLETE_CONTENT_RE = re.compile(
    r"(?:本章)?內容產製未完成|已保留其他成功章節|從(?:本章)?檢查點重試",
    re.IGNORECASE,
)


def normalize_id(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).casefold())


def template_id(data: bytes) -> str:
    return "TPL" + hashlib.sha256(data).hexdigest()[:16].upper()


def normalize_document_text(value: str, *, strip_markdown: bool = True) -> str:
    """Apply the single authoritative Markdown/LaTeX-to-Office transform."""
    text = _CITATION_RE.sub("", str(value))
    protected_paths: list[str] = []

    def protect_path(match: re.Match) -> str:
        protected_paths.append(match.group(0))
        return f"\ue000{len(protected_paths) - 1}\ue001"

    text = re.sub(r"(?i)\b[A-Z]:\\[^\s,，。；;]+|\\\\[^\s,，。；;]+", protect_path, text)
    if strip_markdown:
        text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
        text = re.sub(r"__(.*?)__", r"\1", text)
        text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\\xrightarrow\s*\{([^{}]*)\}", r"—\1→", text)
    text = re.sub(r"\\xleftarrow\s*\{([^{}]*)\}", r"←\1—", text)
    commands = {
        "rightarrow": "→", "leftarrow": "←", "to": "→",
        "ge": "≥", "geq": "≥", "le": "≤", "leq": "≤", "neq": "≠",
        "times": "×", "div": "÷", "pm": "±", "approx": "≈", "infty": "∞",
        "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "theta": "θ",
        "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "phi": "φ", "omega": "ω",
    }
    for command, replacement in commands.items():
        text = re.sub(r"\\" + command + r"\b", replacement, text)
    text = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", "", text)
    text = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", text)
    text = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", text)
    text = re.sub(r"\\[A-Za-z]+\s*\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\([A-Za-z]+)\b", r"\1", text)
    text = re.sub(r"\$([^$]+)\$", r"\1", text)
    for index, path in enumerate(protected_paths):
        text = text.replace(f"\ue000{index}\ue001", path)
    return re.sub(r"[ \t]+(?=\r?$)", "", text, flags=re.MULTILINE).strip()


def canonical_document_text(value: str) -> str:
    text = normalize_document_text(value)
    # PDF fonts/extractors may serialize comparison symbols as their ASCII
    # equivalents.  Treat both representations as the same semantic content.
    text = text.replace("大於等於", "≥").replace(">=", "≥")
    text = text.replace("小於等於", "≤").replace("<=", "≤")
    text = text.replace("不等於", "≠").replace("!=", "≠")
    text = re.sub(r"\[\[REF:[^\]]+\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^#{1,6}\s*", "", text.strip())
    text = re.sub(
        r"^(?:(?:\(?\d+(?:\.\d+)*\)?[.、．):：])|(?:[-*•●▪◦]))\s*", "", text
    )
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff≥≤≠×÷±≈∞α-ω]+", "", text).casefold()


@dataclass(slots=True)
class DocumentBlock:
    type: str
    block_id: str = ""
    text: str = ""
    level: int = 0
    table_id: str = ""
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    asset_name: str = ""
    caption: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    source_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DocumentBlock":
        return cls(
            type=str(value.get("type", "paragraph")),
            block_id=str(value.get("block_id", "")),
            text=str(value.get("text", "")),
            level=int(value.get("level") or 0),
            table_id=str(value.get("table_id", "")),
            headers=[str(item) for item in value.get("headers", [])],
            rows=[[str(cell) for cell in row] for row in value.get("rows", [])],
            asset_name=str(value.get("asset_name", "")),
            caption=str(value.get("caption", "")),
            metadata=dict(value.get("metadata") or {}),
            source_ids=[str(item) for item in value.get("source_ids", [])],
        )


@dataclass(slots=True)
class DocumentSection:
    section_id: str
    title: str = ""
    blocks: list[DocumentBlock] = field(default_factory=list)
    locator_type: str = ""
    locator_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DocumentSection":
        return cls(
            section_id=str(value.get("section_id", "")),
            title=str(value.get("title", "")),
            blocks=[DocumentBlock.from_dict(item) for item in value.get("blocks", [])],
            locator_type=str(value.get("locator_type", "")),
            locator_id=str(value.get("locator_id", "")),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(slots=True)
class DocumentIR:
    sections: list[DocumentSection] = field(default_factory=list)
    template_id: str = ""
    schema_version: int = IR_SCHEMA_VERSION
    warnings: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        ensure_document_ir_ids(self)
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "DocumentIR":
        return ensure_document_ir_ids(cls(
            sections=[DocumentSection.from_dict(item) for item in value.get("sections", [])],
            template_id=str(value.get("template_id", "")),
            schema_version=int(value.get("schema_version") or IR_SCHEMA_VERSION),
            warnings=list(value.get("warnings") or []),
            metadata=dict(value.get("metadata") or {}),
        ))

    @classmethod
    def from_json(cls, value: str) -> "DocumentIR":
        return cls.from_dict(json.loads(value))


def _split_row(line: str) -> list[str]:
    return [normalize_document_text(cell.strip()) for cell in line.strip().strip("|").split("|")]


def _is_separator(line: str) -> bool:
    cells = _split_row(line) if "|" in line else []
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells)


def parse_document_ir(
    content: str,
    *,
    expected_sections: Iterable[dict[str, Any] | str] = (),
    allowed_tables: Iterable[dict[str, Any]] = (),
    template_identity: str = "",
) -> DocumentIR:
    """Parse model text once into a lossless, validated document contract."""
    expected_list = list(expected_sections)
    section_titles: dict[str, str] = {}
    section_ids: dict[str, str] = {}
    for item in expected_list:
        section_id = str(item.get("section_id", "")) if isinstance(item, dict) else str(item)
        title = str(item.get("title", section_id)) if isinstance(item, dict) else section_id
        if section_id:
            section_ids[normalize_id(section_id)] = section_id
            section_titles[section_id] = title
    tables = {normalize_id(item.get("table_id", "")): item for item in allowed_tables if item.get("table_id")}

    ir = DocumentIR(template_id=template_identity)
    by_id: dict[str, DocumentSection] = {}
    current: DocumentSection | None = None
    lines = str(content).replace("\r\n", "\n").split("\n")

    def get_section(requested: str, title: str = "") -> DocumentSection:
        nonlocal current
        normalized = normalize_id(requested)
        resolved = section_ids.get(normalized, requested or "document")
        if resolved not in by_id:
            by_id[resolved] = DocumentSection(resolved, title or section_titles.get(resolved, resolved))
            ir.sections.append(by_id[resolved])
        current = by_id[resolved]
        return current

    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()
        if not line or line.startswith(("<<<FILE:", "<<<END_FILE>>>", "```")):
            index += 1
            continue
        section_match = _SECTION_RE.fullmatch(line)
        if section_match:
            get_section(section_match.group(1))
            index += 1
            continue
        table_match = _TABLE_RE.fullmatch(line)
        if table_match:
            target = tables.get(normalize_id(table_match.group(1)))
            body: list[str] = []
            index += 1
            while index < len(lines) and not re.fullmatch(r"\[\[END_TABLE\]\]", lines[index].strip(), re.IGNORECASE):
                if _SECTION_RE.fullmatch(lines[index].strip()):
                    break
                body.append(lines[index])
                index += 1
            if index < len(lines) and re.fullmatch(r"\[\[END_TABLE\]\]", lines[index].strip(), re.IGNORECASE):
                index += 1
            rows = [_split_row(item) for item in body if "|" in item and not _is_separator(item)]
            headers, values = (rows[0], rows[1:]) if rows else ([], [])
            section = current or get_section(str(target.get("section_id", "document")) if target else "document")
            if target:
                section.blocks.append(DocumentBlock(
                    "table", table_id=str(target["table_id"]), headers=headers, rows=values,
                    metadata={"contracted": True},
                ))
            else:
                section.blocks.append(DocumentBlock("table", headers=headers, rows=values, metadata={"uncontracted": True}))
                ir.warnings.append({"code": "uncontracted_table", "table_id": table_match.group(1), "repair": "section_table"})
            continue
        image_match = _IMAGE_RE.fullmatch(line)
        if image_match:
            section = current or get_section(image_match.group(1))
            section.blocks.append(DocumentBlock(
                "image", asset_name=image_match.group(2).strip(), caption=normalize_document_text(image_match.group(3))
            ))
            index += 1
            continue

        # Inline Markdown tables are represented as tables, never discarded.
        if line.count("|") >= 2 and index + 1 < len(lines) and _is_separator(lines[index + 1]):
            rows = [_split_row(line)]
            index += 2
            while index < len(lines) and lines[index].strip().count("|") >= 2:
                rows.append(_split_row(lines[index]))
                index += 1
            section = current or get_section("document")
            section.blocks.append(DocumentBlock("table", headers=rows[0], rows=rows[1:], metadata={"uncontracted": True}))
            ir.warnings.append({"code": "inline_table", "repair": "section_table"})
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)$", line)
        if heading:
            title = normalize_document_text(heading.group(2))
            if current is None:
                current = get_section(title, title)
            current.blocks.append(DocumentBlock("heading", text=title, level=len(heading.group(1))))
            index += 1
            continue
        list_match = re.match(r"^(?:[-*+]\s+|\d+[.)]\s+)(.*)$", line)
        block_type = "list_item" if list_match else "paragraph"
        text = normalize_document_text(list_match.group(1) if list_match else line)
        if text:
            (current or get_section("document")).blocks.append(DocumentBlock(block_type, text=text))
        index += 1

    if section_ids:
        unknown = [section.section_id for section in ir.sections if normalize_id(section.section_id) not in section_ids]
        if unknown:
            raise ValueError("DocumentIR contains unknown template sections: " + ", ".join(unknown))
    if not any(section.blocks for section in ir.sections):
        raise ValueError("DocumentIR contains no writable blocks")
    return ensure_document_ir_ids(ir)


def merge_document_irs(items: Iterable[DocumentIR], *, template_identity: str = "") -> DocumentIR:
    merged = DocumentIR(template_id=template_identity)
    by_id: dict[str, DocumentSection] = {}
    for item in items:
        merged.warnings.extend(item.warnings)
        for section in item.sections:
            target = by_id.get(section.section_id)
            if target is None:
                target = DocumentSection(
                    section.section_id,
                    section.title,
                    locator_type=section.locator_type,
                    locator_id=section.locator_id,
                    metadata=dict(section.metadata),
                )
                by_id[section.section_id] = target
                merged.sections.append(target)
            target.blocks.extend(section.blocks)
    if not any(section.blocks for section in merged.sections):
        raise ValueError("Merged DocumentIR contains no content")
    ensure_document_ir_ids(merged)
    return merged


def ensure_document_ir_ids(ir: DocumentIR) -> DocumentIR:
    """Assign deterministic IDs so checkpoints, writers and QA share identity."""
    for section in ir.sections:
        if not section.locator_id:
            section.locator_id = section.section_id
        for index, block in enumerate(section.blocks):
            if not block.block_id:
                digest = hashlib.sha256(
                    f"{section.section_id}\0{index}\0{block.type}\0{block.table_id}".encode("utf-8")
                ).hexdigest()[:12].upper()
                block.block_id = "BLK" + digest
            if not block.source_ids:
                values = [block.text, *block.headers, *(cell for row in block.rows for cell in row)]
                block.source_ids = list(dict.fromkeys(
                    match.upper()
                    for value in values
                    for match in re.findall(r"K[0-9A-F]{12}", str(value), re.IGNORECASE)
                ))
    return ir


def document_ir_manifest(ir: DocumentIR) -> dict[str, Any]:
    ensure_document_ir_ids(ir)
    return {
        "schema_version": ir.schema_version,
        "template_id": ir.template_id,
        "sections": [
            {
                "section_id": section.section_id,
                "locator_type": section.locator_type,
                "locator_id": section.locator_id,
                "blocks": [
                    {
                        "block_id": block.block_id,
                        "type": block.type,
                        "table_id": block.table_id,
                        "canonical_units": [unit["canonical"] for unit in document_ir_units(
                            DocumentIR(sections=[DocumentSection(section.section_id, blocks=[block])])
                        )],
                    }
                    for block in section.blocks
                ],
            }
            for section in ir.sections
        ],
    }


def document_ir_to_writer_text(ir: DocumentIR, allowed_table_ids: Iterable[str] = ()) -> str:
    """Serialize IR for the legacy OOXML engine without exposing model text."""
    allowed = {normalize_id(item): item for item in allowed_table_ids}
    output: list[str] = []
    for section in ir.sections:
        output.append(f"[[SECTION:{section.section_id}]]")
        for block in section.blocks:
            if block.type == "heading":
                output.append("#" * max(1, min(6, block.level or 1)) + " " + block.text)
            elif block.type in {"paragraph", "list_item"}:
                output.append(("- " if block.type == "list_item" else "") + block.text)
            elif block.type == "image":
                output.append(f"[[IMAGE:{section.section_id}|{block.asset_name}|{block.caption}]]")
            elif block.type == "table":
                table_target = allowed.get(normalize_id(block.table_id)) if block.table_id else None
                if table_target:
                    output.append(f"[[TABLE:{table_target}]]")
                    output.append(" | ".join(block.headers))
                    output.append(" | ".join("---" for _ in block.headers))
                    output.extend(" | ".join(row) for row in block.rows)
                    output.append("[[END_TABLE]]")
                else:
                    for row in block.rows:
                        pairs = [
                            f"{block.headers[index] or f'欄位 {index + 1}'}：{value}"
                            for index, value in enumerate(row) if value and index < len(block.headers)
                        ]
                        if pairs:
                            output.append("；".join(pairs))
    return "\n".join(output)


def document_ir_units(ir: DocumentIR) -> list[dict[str, str]]:
    units: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for section in ir.sections:
        for block in section.blocks:
            values: list[str] = []
            if block.type in {"heading", "paragraph", "list_item"}:
                values = [block.text]
            elif block.type == "table":
                active_headers = [
                    header for index, header in enumerate(block.headers)
                    if any(index < len(row) and row[index].strip() for row in block.rows)
                ]
                values = [
                    *([] if block.metadata.get("contracted") else active_headers),
                    *(cell for row in block.rows for cell in row),
                ]
            elif block.type == "image" and block.caption:
                values = [block.caption]
            for value in values:
                canonical = canonical_document_text(value)
                identity = (section.section_id, block.table_id, canonical)
                if len(canonical) < 4 or identity in seen:
                    continue
                seen.add(identity)
                units.append({
                    "text": value[:240],
                    "canonical": canonical,
                    "section_id": section.section_id,
                    "block_type": block.type,
                    "table_id": block.table_id,
                })
    return units


def validate_document_ir(
    ir: DocumentIR,
    *,
    expected_section_ids: Iterable[str] = (),
    required_table_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Validate the generation contract before any binary document is delivered.

    A table that contains one or more all-blank rows is still empty.  Likewise,
    the checkpoint placeholder used after a failed section call is not authored
    content and must never make an expected section look complete.
    """
    expected = {normalize_id(item): item for item in expected_section_ids}
    required_tables = {normalize_id(item): item for item in required_table_ids if normalize_id(item)}

    def block_has_content(block: DocumentBlock) -> bool:
        if block.type == "table":
            return any(any(normalize_document_text(cell) for cell in row) for row in block.rows)
        if block.type == "image":
            return bool(block.asset_name.strip())
        text = normalize_document_text(block.text)
        return bool(text) and not _INCOMPLETE_CONTENT_RE.search(text)

    present = {
        normalize_id(section.section_id)
        for section in ir.sections
        if any(block_has_content(block) for block in section.blocks)
    }
    missing = [value for key, value in expected.items() if key not in present]
    empty_tables = [
        {"section_id": section.section_id, "table_id": block.table_id}
        for section in ir.sections for block in section.blocks
        if block.type == "table"
        and not any(any(normalize_document_text(cell) for cell in row) for row in block.rows)
    ]
    incomplete_sections = [
        {
            "section_id": section.section_id,
            "blocks": [
                block.block_id for block in section.blocks
                if block.type != "table" and _INCOMPLETE_CONTENT_RE.search(normalize_document_text(block.text))
            ],
        }
        for section in ir.sections
        if any(
            block.type != "table" and _INCOMPLETE_CONTENT_RE.search(normalize_document_text(block.text))
            for block in section.blocks
        )
    ]
    present_nonempty_tables = {
        normalize_id(block.table_id)
        for section in ir.sections for block in section.blocks
        if block.type == "table"
        and any(any(normalize_document_text(cell) for cell in row) for row in block.rows)
    }
    missing_required_tables = [
        value for key, value in required_tables.items() if key not in present_nonempty_tables
    ]
    failed = bool(missing or incomplete_sections or missing_required_tables)
    return {
        "status": "failed" if failed else ("warning" if empty_tables or ir.warnings else "pass"),
        "severity": "blocking" if failed else ("warning" if empty_tables or ir.warnings else "none"),
        "missing_sections": missing,
        "empty_tables": empty_tables,
        "incomplete_sections": incomplete_sections,
        "missing_required_tables": missing_required_tables,
        "warnings": list(ir.warnings),
        "sections": len(ir.sections),
        "blocks": sum(len(section.blocks) for section in ir.sections),
    }
