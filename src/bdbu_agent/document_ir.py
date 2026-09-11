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
from typing import Any, Iterable, Mapping

from .document_findings import is_unresolved_document_value, unresolved_document_placeholders
from .protocol_registry import DOCUMENT_IR


IR_SCHEMA_VERSION = DOCUMENT_IR.version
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

_STRUCTURAL_VALIDATION_FIELDS = (
    "missing_sections",
    "incomplete_sections",
    "missing_required_tables",
    "missing_required_fields",
    "blank_required_fields",
    "row_width_errors",
    "unknown_sections",
    "unknown_tables",
    "misplaced_tables",
    "duplicate_section_ids",
    "duplicate_table_ids",
    "duplicate_block_ids",
    "invalid_source_ids",
    "placeholder_blocks",
    "placeholder_cells",
)


def document_ir_is_structurally_valid(
    validation: Mapping[str, Any] | None,
) -> bool:
    """Return whether a validation result is safe for deterministic writing.

    ``status == warning`` is intentionally allowed here. DocumentIR warnings
    include recoverable knowledge-grounding and optional-table diagnostics;
    they must not invalidate an otherwise complete DOCX/PDF conversion chain.
    Persisted validation records created before ``structurally_valid`` was
    added are inferred from the same explicit structural failure fields.
    """
    if not isinstance(validation, Mapping):
        return False
    explicit = validation.get("structurally_valid")
    if isinstance(explicit, bool):
        return explicit
    if validation.get("status") == "failed":
        return False
    if validation.get("invalid_schema_version"):
        return False
    return not any(validation.get(field) for field in _STRUCTURAL_VALIDATION_FIELDS)


def normalize_id(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value).casefold())


def _build_locator_indexes(
    items: Iterable[Any],
    identifier,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Index permanent IDs without allowing normalized-key overwrite.

    Normalization is retained only as a backward-compatible alias.  A fallback
    alias is usable when it identifies exactly one contract; collisions such as
    ``risk-table``/``risktable`` must never be guessed.
    """
    exact: dict[str, list[Any]] = {}
    aliases: dict[str, list[Any]] = {}
    for item in items:
        value = str(identifier(item) or "").strip()
        if not value:
            continue
        exact.setdefault(value, []).append(item)
        aliases.setdefault(normalize_id(value), []).append(item)
    return exact, aliases


def _resolve_locator(
    requested: str,
    exact: dict[str, list[Any]],
    aliases: dict[str, list[Any]],
) -> tuple[Any | None, str]:
    value = str(requested or "").strip()
    candidates = exact.get(value, [])
    if candidates:
        return (candidates[0], "exact") if len(candidates) == 1 else (None, "ambiguous")
    candidates = aliases.get(normalize_id(value), [])
    if len(candidates) == 1:
        return candidates[0], "alias"
    return (None, "ambiguous") if candidates else (None, "missing")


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
    section_contracts: list[tuple[str, str]] = []
    for item in expected_list:
        section_id = str(item.get("section_id", "")) if isinstance(item, dict) else str(item)
        title = str(item.get("title", section_id)) if isinstance(item, dict) else section_id
        if section_id:
            section_contracts.append((section_id, title))
            section_titles[section_id] = title
    section_exact, section_aliases = _build_locator_indexes(section_contracts, lambda item: item[0])
    table_contracts = [dict(item) for item in allowed_tables if item.get("table_id")]
    table_exact, table_aliases = _build_locator_indexes(
        table_contracts, lambda item: item.get("table_id", "")
    )

    ir = DocumentIR(template_id=template_identity)
    by_id: dict[str, DocumentSection] = {}
    current: DocumentSection | None = None
    lines = str(content).replace("\r\n", "\n").split("\n")

    def get_section(requested: str, title: str = "") -> DocumentSection:
        nonlocal current
        match, match_status = _resolve_locator(requested, section_exact, section_aliases)
        if match_status == "ambiguous":
            raise ValueError(f"DocumentIR section ID alias is ambiguous: {requested}")
        resolved = match[0] if match is not None else (requested or "document")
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
            target, target_status = _resolve_locator(
                table_match.group(1), table_exact, table_aliases
            )
            if target_status == "ambiguous":
                raise ValueError(
                    f"DocumentIR table ID alias is ambiguous: {table_match.group(1)}"
                )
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

    if section_contracts:
        unknown = [
            section.section_id
            for section in ir.sections
            if _resolve_locator(section.section_id, section_exact, section_aliases)[0] is None
        ]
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
            values = [block.text, block.caption, *block.headers, *(cell for row in block.rows for cell in row)]
            inferred = [match.upper() for value in values for match in re.findall(
                r"K[0-9A-F]{12}", str(value), re.IGNORECASE
            )]
            block.source_ids = list(dict.fromkeys([*block.source_ids, *inferred]))
            # Evidence identity belongs to typed metadata.  It must never leak
            # into Word/PDF body text where it changes layout and confuses users.
            def detach(value: str) -> str:
                cleaned = re.sub(
                    r"\s*\[?\bK[0-9A-F]{12}\b\]?",
                    "",
                    str(value or ""),
                    flags=re.IGNORECASE,
                )
                cleaned = re.sub(r"\s*[,，;；]\s*(?=[,，;；]|$)", "", cleaned)
                return re.sub(r"[ \t]+(?=\r?$)", "", cleaned, flags=re.MULTILINE).strip()

            block.text = detach(block.text)
            block.caption = detach(block.caption)
            block.headers = [detach(value) for value in block.headers]
            block.rows = [[detach(value) for value in row] for row in block.rows]
    return ir


def apply_document_layout_budget(
    ir: DocumentIR,
    *,
    document_strategy: str = "完整內容優先",
) -> dict[str, Any]:
    """Reduce paragraph-spacing drift without deleting generated content.

    Only consecutive text-like blocks are folded together. Tables, images and
    headings remain at their original positions; all text and source IDs are
    retained in the surviving block. This is a layout compilation step, not a
    summarizer or QA content filter.
    """
    limits = {
        "完整內容優先": 2,
        "版面優先": 2,
        "嚴格版面": 1,
        "摘要優先": 1,
    }
    limit = limits.get(document_strategy, 2)
    text_types = {"paragraph", "text", "list_item"}
    before = sum(len(section.blocks) for section in ir.sections)
    compacted_runs = 0
    merged_blocks = 0

    for section in ir.sections:
        output: list[DocumentBlock] = []
        run: list[DocumentBlock] = []

        def flush() -> None:
            nonlocal compacted_runs, merged_blocks
            if not run:
                return
            if len(run) <= limit:
                output.extend(run)
                run.clear()
                return
            survivors = run[:limit]
            target = survivors[-1]
            overflow = run[limit:]
            pieces = [target.text]
            for block in overflow:
                text = block.text
                if block.type == "list_item" and text:
                    text = "• " + text
                if text:
                    pieces.append(text)
                target.source_ids = list(dict.fromkeys([
                    *target.source_ids, *block.source_ids
                ]))
                target.metadata.setdefault("merged_block_ids", []).append(block.block_id)
            target.text = "\n".join(piece for piece in pieces if piece)
            target.type = "paragraph"
            output.extend(survivors)
            compacted_runs += 1
            merged_blocks += len(overflow)
            run.clear()

        for block in section.blocks:
            if block.type in text_types and block.text.strip():
                run.append(block)
                continue
            flush()
            output.append(block)
        flush()
        section.blocks = output

    ensure_document_ir_ids(ir)
    after = sum(len(section.blocks) for section in ir.sections)
    audit = {
        "status": "compacted" if merged_blocks else "unchanged",
        "strategy": document_strategy,
        "max_consecutive_text_blocks": limit,
        "blocks_before": before,
        "blocks_after": after,
        "merged_blocks": merged_blocks,
        "compacted_runs": compacted_runs,
        "content_removed": False,
    }
    if merged_blocks:
        ir.warnings.append({
            "code": "layout_block_budget_applied",
            "severity": "warning",
            "message": (
                f"為降低 Word 分頁漂移，已合併 {merged_blocks} 個連續文字區塊；"
                "原文與來源識別均完整保留"
            ),
            "details": dict(audit),
        })
    return audit


def repair_document_ir_contract(
    ir: DocumentIR,
    *,
    allowed_tables: Iterable[dict[str, Any]] = (),
) -> DocumentIR:
    """Repair stale/model-authored table locators without losing prose.

    A unique header signature may be rebound to an application-owned table ID.
    Layout echoes are removed and every other unknown table is downgraded to a
    paragraph inside its original section, so one locator cannot invalidate the
    entire document.
    """
    contracts = [dict(item) for item in allowed_tables if item.get("table_id")]
    by_id = {str(item["table_id"]): item for item in contracts}

    def required_field_ids(contract: dict[str, Any]) -> set[str]:
        fields = [item for item in contract.get("fields", []) if item.get("field_id")]
        explicit = {str(item["field_id"]) for item in fields if item.get("required") is True}
        if explicit:
            return explicit
        if contract.get("required"):
            return {
                str(item["field_id"])
                for item in fields
                if item.get("required") is not False
            }
        return set()

    def clear_optional_placeholders(
        section: DocumentSection,
        block: DocumentBlock,
        contract: dict[str, Any],
    ) -> None:
        field_ids = [
            str(item.get("field_id") or "")
            for item in contract.get("fields", [])
        ]
        required = required_field_ids(contract)
        cleared: list[dict[str, Any]] = []
        disclosed: list[dict[str, Any]] = []
        for row_index, row in enumerate(block.rows):
            for column, value in enumerate(row):
                field_id = field_ids[column] if column < len(field_ids) else ""
                if not field_id or not is_unresolved_document_value(value):
                    continue
                if field_id in required:
                    row[column] = "來源文件未提供此欄位資料"
                    disclosed.append({
                        "row": row_index,
                        "column": column,
                        "field_id": field_id,
                    })
                else:
                    row[column] = ""
                    cleared.append({
                        "row": row_index,
                        "column": column,
                        "field_id": field_id,
                    })
        if cleared:
            block.metadata["optional_placeholders_cleared"] = cleared
            ir.warnings.append({
                "code": "optional_table_placeholders_cleared",
                "severity": "info",
                "section_id": section.section_id,
                "table_id": block.table_id,
                "count": len(cleared),
            })
        if disclosed:
            block.metadata["required_source_gaps_disclosed"] = disclosed
            ir.warnings.append({
                "code": "required_field_source_gap_disclosed",
                "severity": "recoverable",
                "section_id": section.section_id,
                "table_id": block.table_id,
                "count": len(disclosed),
                "message": "必填欄位沒有可驗證資料，已以明確的來源缺口說明取代占位值",
            })
        if (
            cleared
            and contract.get("required")
            and not required
            and block.rows
            and not any(any(normalize_document_text(cell) for cell in row) for row in block.rows)
            and block.rows[0]
        ):
            # A blank-row template is only heuristically required.  When the
            # model supplied placeholders for every optional field, preserve
            # the table and disclose the evidence gap instead of inventing a
            # vulnerability, date, identifier or other business fact.
            block.rows[0][0] = "來源文件未提供此表格資料"
            block.metadata["source_gap_disclosed"] = True
            ir.warnings.append({
                "code": "required_table_source_gap_disclosed",
                "severity": "recoverable",
                "section_id": section.section_id,
                "table_id": block.table_id,
                "message": "必要表格沒有可驗證資料，已明確標示來源缺口",
            })

    def signature(values: Iterable[str]) -> tuple[str, ...]:
        return tuple(normalize_id(value) for value in values if normalize_id(value))

    by_headers: dict[tuple[str, ...], list[dict]] = {}
    for contract in contracts:
        fields = list(contract.get("fields") or [])
        for values in (
            [str(item.get("field_id") or "") for item in fields],
            [str(item.get("title") or "") for item in fields],
        ):
            key = signature(values)
            if key:
                by_headers.setdefault(key, []).append(contract)

    for section in ir.sections:
        repaired: list[DocumentBlock] = []
        for block in section.blocks:
            if block.type != "table":
                repaired.append(block)
                continue
            if block.table_id in by_id:
                clear_optional_placeholders(section, block, by_id[block.table_id])
                repaired.append(block)
                continue
            matches = by_headers.get(signature(block.headers), [])
            matches = list({str(item["table_id"]): item for item in matches}.values())
            if len(matches) == 1:
                old_id = block.table_id
                block.table_id = str(matches[0]["table_id"])
                block.metadata["contracted"] = True
                clear_optional_placeholders(section, block, matches[0])
                ir.warnings.append({
                    "code": "table_contract_rebound",
                    "severity": "recoverable",
                    "section_id": section.section_id,
                    "from": old_id,
                    "to": block.table_id,
                })
                repaired.append(block)
                continue
            nonempty_headers = [value for value in block.headers if str(value).strip()]
            nonempty_rows = [
                [value for value in row if str(value).strip()]
                for row in block.rows if any(str(value).strip() for value in row)
            ]
            if not nonempty_headers and len(nonempty_rows) <= 1 and all(
                len(row) <= 1 for row in nonempty_rows
            ):
                ir.warnings.append({
                    "code": "layout_table_echo_removed",
                    "severity": "info",
                    "section_id": section.section_id,
                    "table_id": block.table_id,
                })
                continue
            values = [*nonempty_headers, *(value for row in nonempty_rows for value in row)]
            if values:
                repaired.append(DocumentBlock(
                    type="paragraph",
                    block_id=block.block_id,
                    text="；".join(values),
                    metadata={**block.metadata, "downgraded_from_table_id": block.table_id},
                    source_ids=list(block.source_ids),
                ))
            ir.warnings.append({
                "code": "unknown_table_downgraded",
                "severity": "recoverable",
                "section_id": section.section_id,
                "table_id": block.table_id,
            })
        section.blocks = repaired
    return ensure_document_ir_ids(ir)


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


def _document_ir_text(
    ir: DocumentIR,
    allowed_table_ids: Iterable[str] = (),
    *,
    include_evidence_ids: bool = False,
) -> str:
    ensure_document_ir_ids(ir)
    allowed = [str(item).strip() for item in allowed_table_ids if str(item).strip()]
    allowed_exact, allowed_aliases = _build_locator_indexes(allowed, lambda item: item)
    output: list[str] = []
    for section in ir.sections:
        output.append(f"[[SECTION:{section.section_id}]]")
        for block in section.blocks:
            evidence = (
                " [" + ", ".join(block.source_ids) + "]"
                if include_evidence_ids and block.source_ids else ""
            )
            if block.type == "heading":
                output.append("#" * max(1, min(6, block.level or 1)) + " " + block.text + evidence)
            elif block.type in {"paragraph", "list_item"}:
                output.append(("- " if block.type == "list_item" else "") + block.text + evidence)
            elif block.type == "image":
                output.append(f"[[IMAGE:{section.section_id}|{block.asset_name}|{block.caption}{evidence}]]")
            elif block.type == "table":
                table_target, _match_status = (
                    _resolve_locator(block.table_id, allowed_exact, allowed_aliases)
                    if block.table_id else (None, "missing")
                )
                if table_target:
                    output.append(f"[[TABLE:{table_target}]]")
                    output.append(" | ".join(block.headers))
                    output.append(" | ".join("---" for _ in block.headers))
                    output.extend(" | ".join(row) + evidence for row in block.rows)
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


def document_ir_to_writer_text(ir: DocumentIR, allowed_table_ids: Iterable[str] = ()) -> str:
    """Serialize IR for OOXML writers without exposing internal evidence IDs."""
    return _document_ir_text(ir, allowed_table_ids, include_evidence_ids=False)


def document_ir_to_grounding_text(ir: DocumentIR, allowed_table_ids: Iterable[str] = ()) -> str:
    """Serialize an audit-only view that rejoins evidence stored in metadata."""
    return _document_ir_text(ir, allowed_table_ids, include_evidence_ids=True)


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
                    # A table_id means the header is an immutable template
                    # contract (often an internal field_id), not generated
                    # prose that must literally appear in the Word file.
                    *([] if block.table_id or block.metadata.get("contracted") else active_headers),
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
    expected_sections: Iterable[dict[str, Any] | str] = (),
    allowed_tables: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    """Validate the generation contract before any binary document is delivered.

    A table that contains one or more all-blank rows is still empty.  Likewise,
    the checkpoint placeholder used after a failed section call is not authored
    content and must never make an expected section look complete.
    """
    expected_contracts = list(expected_sections)
    expected_ids = [str(item).strip() for item in expected_section_ids if str(item).strip()]
    for item in expected_contracts:
        section_id = str(item.get("section_id", "")) if isinstance(item, dict) else str(item)
        if section_id.strip():
            expected_ids.append(section_id.strip())
    expected_ids = list(dict.fromkeys(expected_ids))
    expected_exact, expected_aliases = _build_locator_indexes(expected_ids, lambda item: item)
    table_contracts = [dict(item) for item in allowed_tables if str(item.get("table_id") or "").strip()]
    table_exact, table_aliases = _build_locator_indexes(
        table_contracts, lambda item: item.get("table_id", "")
    )
    placement_ids = [
        *expected_ids,
        *(
            str(item.get("section_id") or "").strip()
            for item in table_contracts
            if str(item.get("section_id") or "").strip()
        ),
    ]
    placement_ids = list(dict.fromkeys(placement_ids))
    placement_exact, placement_aliases = _build_locator_indexes(placement_ids, lambda item: item)
    required_tables = [str(item).strip() for item in required_table_ids if str(item).strip()]
    for table in table_contracts:
        if table.get("required"):
            required_tables.append(str(table.get("table_id") or "").strip())
    required_tables = list(dict.fromkeys(item for item in required_tables if item))
    required_exact, required_aliases = _build_locator_indexes(required_tables, lambda item: item)

    def required_fields(table: dict[str, Any]) -> list[str]:
        fields = [item for item in table.get("fields", []) if item.get("field_id")]
        explicit = [str(item["field_id"]) for item in fields if item.get("required") is True]
        if explicit:
            return explicit
        if table.get("required"):
            return [str(item["field_id"]) for item in fields if item.get("required") is not False]
        return []

    def block_has_content(block: DocumentBlock) -> bool:
        if block.type == "table":
            return any(
                any(
                    normalize_document_text(cell)
                    and not is_unresolved_document_value(cell)
                    for cell in row
                )
                for row in block.rows
            )
        if block.type == "image":
            return bool(block.asset_name.strip())
        if block.type == "heading":
            return False
        text = normalize_document_text(block.text)
        return bool(text) and not (
            _INCOMPLETE_CONTENT_RE.search(text)
            or unresolved_document_placeholders(text)
            or is_unresolved_document_value(text)
        )

    present: set[str] = set()
    for section in ir.sections:
        if not any(block_has_content(block) for block in section.blocks):
            continue
        matched, _match_status = _resolve_locator(
            section.section_id, expected_exact, expected_aliases
        )
        if matched is not None:
            present.add(str(matched))
    missing = [value for value in expected_ids if value not in present]
    empty_tables = [
        {"section_id": section.section_id, "table_id": block.table_id}
        for section in ir.sections for block in section.blocks
        if block.type == "table"
        and not any(
            any(
                normalize_document_text(cell)
                and not is_unresolved_document_value(cell)
                for cell in row
            )
            for row in block.rows
        )
    ]
    incomplete_sections = [
        {
            "section_id": section.section_id,
            "blocks": [
                block.block_id for block in section.blocks
                if block.type != "table" and (
                    _INCOMPLETE_CONTENT_RE.search(normalize_document_text(block.text))
                    or unresolved_document_placeholders(normalize_document_text(block.text))
                    or is_unresolved_document_value(block.text)
                )
            ],
        }
        for section in ir.sections
        if any(
            block.type != "table" and (
                _INCOMPLETE_CONTENT_RE.search(normalize_document_text(block.text))
                or unresolved_document_placeholders(normalize_document_text(block.text))
                or is_unresolved_document_value(block.text)
            )
            for block in section.blocks
        )
    ]
    present_nonempty_tables: set[str] = set()
    for section in ir.sections:
        for block in section.blocks:
            if block.type != "table" or not any(
                any(
                    normalize_document_text(cell)
                    and not is_unresolved_document_value(cell)
                    for cell in row
                )
                for row in block.rows
            ):
                continue
            matched, _match_status = _resolve_locator(
                block.table_id, required_exact, required_aliases
            )
            if matched is not None:
                present_nonempty_tables.add(str(matched))
    missing_required_tables = [
        value for value in required_tables if value not in present_nonempty_tables
    ]
    section_counts: dict[str, int] = {}
    table_counts: dict[str, int] = {}
    block_counts: dict[str, int] = {}
    unknown_sections: list[str] = []
    unknown_tables: list[dict[str, str]] = []
    misplaced_tables: list[dict[str, str]] = []
    row_width_errors: list[dict[str, Any]] = []
    missing_required_fields: list[dict[str, Any]] = []
    blank_required_fields: list[dict[str, Any]] = []
    invalid_source_ids: list[dict[str, str]] = []
    placeholder_blocks: list[dict[str, str]] = []
    placeholder_cells: list[dict[str, Any]] = []

    for section in ir.sections:
        section_key = str(section.section_id).strip()
        section_counts[section_key] = section_counts.get(section_key, 0) + 1
        expected_section, _section_match_status = _resolve_locator(
            section.section_id, expected_exact, expected_aliases
        )
        if expected_ids and expected_section is None:
            unknown_sections.append(section.section_id)
        for block in section.blocks:
            if block.block_id:
                block_counts[block.block_id] = block_counts.get(block.block_id, 0) + 1
            for source_id in block.source_ids:
                if not re.fullmatch(r"K[0-9A-F]{12}", source_id):
                    invalid_source_ids.append({"block_id": block.block_id, "source_id": source_id})
            values = [block.text, *block.headers, *(cell for row in block.rows for cell in row)]
            for value in values:
                for bracket in re.findall(r"\[([^\]]*K[^\]]*)\]", str(value)):
                    for candidate in re.findall(r"\bK(?=[0-9A-Za-z]*\d)[0-9A-Za-z]+\b", bracket):
                        if not re.fullmatch(r"K[0-9A-F]{12}", candidate):
                            invalid_source_ids.append({"block_id": block.block_id, "source_id": candidate})
            if block.type != "table":
                if unresolved_document_placeholders(block.text) or is_unresolved_document_value(block.text):
                    placeholder_blocks.append({
                        "section_id": section.section_id,
                        "block_id": block.block_id,
                        "value": str(block.text)[:160],
                    })
                continue
            table_key = str(block.table_id).strip()
            table_counts[table_key] = table_counts.get(table_key, 0) + 1
            contract, _table_match_status = _resolve_locator(
                block.table_id, table_exact, table_aliases
            )
            if table_contracts and contract is None:
                unknown_tables.append({"section_id": section.section_id, "table_id": block.table_id})
                continue
            if contract is None:
                expected_width = len(block.headers)
                for row_index, row in enumerate(block.rows):
                    if len(row) != expected_width:
                        row_width_errors.append({
                            "section_id": section.section_id,
                            "table_id": block.table_id,
                            "row": row_index,
                            "expected": expected_width,
                            "actual": len(row),
                        })
                continue
            contract_section = str(contract.get("section_id", "")).strip()
            actual_placement, _actual_status = _resolve_locator(
                section.section_id, placement_exact, placement_aliases
            )
            expected_placement, _expected_status = _resolve_locator(
                contract_section, placement_exact, placement_aliases
            )
            if (
                contract_section
                and (
                    actual_placement is None
                    or expected_placement is None
                    or str(actual_placement) != str(expected_placement)
                )
            ):
                misplaced_tables.append({
                    "table_id": block.table_id,
                    "expected_section_id": str(contract.get("section_id") or ""),
                    "actual_section_id": section.section_id,
                })
            contract_fields = [
                str(item.get("field_id"))
                for item in contract.get("fields", [])
                if item.get("field_id")
            ]
            if contract_fields and block.headers != contract_fields:
                missing_required_fields.append({
                    "section_id": section.section_id,
                    "table_id": block.table_id,
                    "expected_headers": contract_fields,
                    "actual_headers": list(block.headers),
                })
            expected_width = len(contract_fields) if contract_fields else len(block.headers)
            required_indexes = {
                field_id: contract_fields.index(field_id)
                for field_id in required_fields(contract)
                if field_id in contract_fields
            }
            for row_index, row in enumerate(block.rows):
                if len(row) != expected_width:
                    row_width_errors.append({
                        "section_id": section.section_id,
                        "table_id": block.table_id,
                        "row": row_index,
                        "expected": expected_width,
                        "actual": len(row),
                    })
                for field_id, column in required_indexes.items():
                    if (
                        column >= len(row)
                        or not normalize_document_text(row[column])
                        or is_unresolved_document_value(row[column])
                        or unresolved_document_placeholders(str(row[column]))
                    ):
                        blank_required_fields.append({
                            "section_id": section.section_id,
                            "table_id": block.table_id,
                            "row": row_index,
                            "field_id": field_id,
                        })
                for column, value in enumerate(row):
                    if (
                        is_unresolved_document_value(value)
                        or unresolved_document_placeholders(str(value))
                    ):
                        placeholder_cells.append({
                            "section_id": section.section_id,
                            "table_id": block.table_id,
                            "row": row_index,
                            "column": column,
                            "value": str(value)[:160],
                        })

    duplicate_sections = [key for key, count in section_counts.items() if key and count > 1]
    duplicate_tables = [key for key, count in table_counts.items() if key and count > 1]
    duplicate_blocks = [key for key, count in block_counts.items() if key and count > 1]
    invalid_schema_version = ir.schema_version != IR_SCHEMA_VERSION
    failed = bool(
        missing
        or incomplete_sections
        or missing_required_tables
        or unknown_sections
        or unknown_tables
        or misplaced_tables
        or row_width_errors
        or missing_required_fields
        or blank_required_fields
        or invalid_source_ids
        or placeholder_blocks
        or placeholder_cells
        or duplicate_sections
        or duplicate_tables
        or duplicate_blocks
        or invalid_schema_version
    )
    return {
        "status": "failed" if failed else ("warning" if empty_tables or ir.warnings else "pass"),
        "severity": "blocking" if failed else ("warning" if empty_tables or ir.warnings else "none"),
        "structurally_valid": not failed,
        "invalid_schema_version": invalid_schema_version,
        "missing_sections": missing,
        "empty_tables": empty_tables,
        "incomplete_sections": incomplete_sections,
        "missing_required_tables": missing_required_tables,
        "missing_required_fields": missing_required_fields,
        "blank_required_fields": blank_required_fields,
        "row_width_errors": row_width_errors,
        "unknown_sections": unknown_sections,
        "unknown_tables": unknown_tables,
        "misplaced_tables": misplaced_tables,
        "duplicate_section_ids": duplicate_sections,
        "duplicate_table_ids": duplicate_tables,
        "duplicate_block_ids": duplicate_blocks,
        "invalid_source_ids": invalid_source_ids,
        "placeholder_blocks": placeholder_blocks,
        "placeholder_cells": placeholder_cells,
        "warnings": list(ir.warnings),
        "sections": len(ir.sections),
        "blocks": sum(len(section.blocks) for section in ir.sections),
    }
