"""Deterministic planning and structured parsing for long-document generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Any, Iterable

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from .document_ir import DocumentIR, repair_document_ir_contract, validate_document_ir
from .protocol_registry import DOCUMENT_IR


DOCUMENT_OUTPUT_SCHEMA_VERSION = DOCUMENT_IR.version


_SOURCE_ID_SCHEMA = {
    "type": "array",
    "items": {"type": "string", "pattern": "^K[0-9A-F]{12}$"},
    "uniqueItems": True,
}
_BLOCK_COMMON_PROPERTIES = {
    "block_id": {"type": "string", "minLength": 1},
    "metadata": {"type": "object"},
    "source_ids": _SOURCE_ID_SCHEMA,
}


def _text_block_schema(block_type: str, *, heading: bool = False) -> dict[str, Any]:
    properties = {
        **_BLOCK_COMMON_PROPERTIES,
        "type": {"const": block_type},
        "text": {"type": "string", "minLength": 1},
    }
    required = ["type", "text"]
    if heading:
        properties["level"] = {"type": "integer", "minimum": 1, "maximum": 6}
        required.append("level")
    return {
        "type": "object",
        "required": required,
        "additionalProperties": False,
        "properties": properties,
    }


def _image_block_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "required": ["type", "asset_name"],
        "additionalProperties": False,
        "properties": {
            **_BLOCK_COMMON_PROPERTIES,
            "type": {"const": "image"},
            "asset_name": {"type": "string", "minLength": 1},
            "caption": {"type": "string"},
        },
    }


def _table_required_field_ids(table: dict[str, Any]) -> list[str]:
    fields = [item for item in table.get("fields", []) if item.get("field_id")]
    explicitly_required = [str(item["field_id"]) for item in fields if item.get("required") is True]
    if explicitly_required:
        return explicitly_required
    if table.get("required"):
        return [str(item["field_id"]) for item in fields if item.get("required") is not False]
    return []


def _table_block_schema(table: dict[str, Any]) -> dict[str, Any]:
    table_id = str(table.get("table_id") or "")
    field_ids = [
        str(item.get("field_id"))
        for item in table.get("fields", [])
        if item.get("field_id")
    ]
    required_fields = set(_table_required_field_ids(table))
    if field_ids:
        header_schema: dict[str, Any] = {
            "type": "array",
            "prefixItems": [{"const": field_id} for field_id in field_ids],
            "items": False,
            "minItems": len(field_ids),
            "maxItems": len(field_ids),
        }
        row_schema: dict[str, Any] = {
            "type": "array",
            "prefixItems": [
                {
                    "type": "string",
                    **({"minLength": 1} if field_id in required_fields else {}),
                }
                for field_id in field_ids
            ],
            "items": False,
            "minItems": len(field_ids),
            "maxItems": len(field_ids),
        }
    else:
        # Some legacy/visually complex Word tables have a stable table ID but
        # no compiled field contract. Draft 2020-12 forbids an empty
        # `prefixItems`, so use a valid dynamic-width schema and leave exact
        # header/row-width matching to the existing local DocumentIR QA.
        header_schema = {
            "type": "array",
            "items": {"type": "string", "minLength": 1},
            "minItems": 1,
            "uniqueItems": True,
        }
        row_schema = {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
        }
    return {
        "type": "object",
        "required": ["type", "table_id", "headers", "rows"],
        "additionalProperties": False,
        "properties": {
            **_BLOCK_COMMON_PROPERTIES,
            "type": {"const": "table"},
            "table_id": {"const": table_id},
            "headers": header_schema,
            "rows": {
                "type": "array",
                "items": row_schema,
                "minItems": 1,
            },
        },
    }


def _section_schema(section: dict[str, Any], tables: list[dict[str, Any]]) -> dict[str, Any]:
    section_id = str(section.get("section_id") or "")
    owned_tables = [table for table in tables if str(table.get("section_id") or "") == section_id]
    block_variants = [
        _text_block_schema("heading", heading=True),
        _text_block_schema("paragraph"),
        _text_block_schema("list_item"),
        _image_block_schema(),
        *[_table_block_schema(table) for table in owned_tables],
    ]
    section_schema: dict[str, Any] = {
        "type": "object",
        "required": ["section_id", "blocks"],
        "additionalProperties": False,
        "properties": {
            "section_id": {"const": section_id},
            "title": {"type": "string"},
            "locator_type": {"type": "string"},
            "locator_id": {"type": "string"},
            "metadata": {"type": "object"},
            "blocks": {
                "type": "array",
                "minItems": 1,
                "items": {"oneOf": block_variants},
            },
        },
    }
    required_tables = [table for table in owned_tables if table.get("required")]
    if required_tables:
        section_schema["properties"]["blocks"]["allOf"] = [
            {
                "contains": {
                    "type": "object",
                    "required": ["type", "table_id"],
                    "properties": {
                        "type": {"const": "table"},
                        "table_id": {"const": str(table["table_id"])},
                    },
                },
                "minContains": 1,
                "maxContains": 1,
            }
            for table in required_tables
        ]
    return section_schema


def _generic_section_schema(tables: list[dict[str, Any]]) -> dict[str, Any]:
    block_variants = [
        _text_block_schema("heading", heading=True),
        _text_block_schema("paragraph"),
        _text_block_schema("list_item"),
        _image_block_schema(),
        *[_table_block_schema(table) for table in tables],
    ]
    return {
        "type": "object",
        "required": ["section_id", "blocks"],
        "additionalProperties": False,
        "properties": {
            "section_id": {"type": "string", "minLength": 1},
            "title": {"type": "string"},
            "locator_type": {"type": "string"},
            "locator_id": {"type": "string"},
            "metadata": {"type": "object"},
            "blocks": {
                "type": "array",
                "minItems": 1,
                "items": {"oneOf": block_variants},
            },
        },
    }


def document_ir_json_schema(sections: Iterable[dict], allowed_tables: Iterable[dict] = ()) -> dict:
    section_list = [dict(item) for item in sections if item.get("section_id")]
    tables = [dict(item) for item in allowed_tables if item.get("table_id")]
    section_variants = [_section_schema(section, tables) for section in section_list]
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "BDBU DocumentIR",
        "type": "object",
        "required": ["schema_version", "sections"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": DOCUMENT_OUTPUT_SCHEMA_VERSION},
            "sections": {
                "type": "array",
                "minItems": 1,
                "items": (
                    {"oneOf": section_variants}
                    if section_variants
                    else _generic_section_schema(tables)
                ),
            },
        },
    }
    Draft202012Validator.check_schema(schema)
    return schema


def section_ir_transport_schema(
    sections: Iterable[dict], allowed_tables: Iterable[dict] = ()
) -> dict:
    """Return the small schema sent to local model grammar engines.

    The model supplies content and stable contract references only. Python
    normalizes aliases and validates the result against the complete
    ``document_ir_json_schema`` before any writer sees it. This avoids large
    oneOf/prefixItems/uniqueItems grammars that local gateways only partially
    implement.
    """
    section_ids = [str(item.get("section_id")) for item in sections if item.get("section_id")]
    table_ids = [str(item.get("table_id")) for item in allowed_tables if item.get("table_id")]
    block_properties = {
        "type": {
            "type": "string",
            "enum": ["paragraph", "heading", "list_item", "table", "image", "text"],
        },
        "text": {"type": "string"},
        "content": {"type": "string"},
        "level": {"type": "integer", "minimum": 1, "maximum": 6},
        "table_id": ({"type": "string", "enum": table_ids} if table_ids else {"type": "string"}),
        "headers": {"type": "array", "items": {"type": "string"}},
        "fields": {"type": "array", "items": {"type": "string"}},
        "rows": {
                "type": "array",
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
            },
        },
        "asset_name": {"type": "string"},
        "caption": {"type": "string"},
        "source_id": {"type": "string"},
        "source_ids": {"type": "array", "items": {"type": "string"}},
        "metadata": {"type": "object"},
    }
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "BDBU SectionIR transport",
        "type": "object",
        "required": ["schema_version", "sections"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": DOCUMENT_OUTPUT_SCHEMA_VERSION},
            "sections": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": ["section_id", "blocks"],
                    "additionalProperties": False,
                    "properties": {
                        "section_id": (
                            {"type": "string", "enum": section_ids}
                            if section_ids else {"type": "string", "minLength": 1}
                        ),
                        "title": {"type": "string"},
                        "blocks": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "required": ["type"],
                                "additionalProperties": False,
                                "properties": block_properties,
                            },
                        },
                    },
                },
            },
        },
    }
    Draft202012Validator.check_schema(schema)
    return schema


def _balanced_json_value_at(text: str, start: int) -> str:
    stack: list[str] = []
    in_string = False
    escaped = False
    pairs = {"}": "{", "]": "["}
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            stack.append(char)
        elif char in "]}":
            if not stack or stack[-1] != pairs[char]:
                raise ValueError("DocumentIR response contains unbalanced JSON")
            stack.pop()
            if not stack:
                return text[start:index + 1]
    raise ValueError("DocumentIR response contains incomplete JSON")


def _extract_json_object(content: str) -> dict:
    """Perform deterministic wrapper repair only; never interpret Markdown as a document."""
    text = str(content or "").lstrip("\ufeff").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []
    if not candidates:
        for start, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                candidates.append(_balanced_json_value_at(text, start))
                if len(candidates) >= 64:
                    break
            except ValueError:
                continue
    value: Any = None
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            break
        except json.JSONDecodeError as exc:
            last_error = exc
    if value is None:
        if last_error is not None:
            raise ValueError("DocumentIR response contains no valid JSON object") from last_error
        raise ValueError("DocumentIR response contains no JSON object")
    if isinstance(value, list):
        value = {"schema_version": DOCUMENT_OUTPUT_SCHEMA_VERSION, "sections": value}
    if isinstance(value, dict):
        for wrapper in ("document_ir", "document"):
            nested = value.get(wrapper)
            if set(value) == {wrapper} and isinstance(nested, dict):
                value = nested
                break
    if not isinstance(value, dict):
        raise ValueError("DocumentIR JSON root must be an object")
    return value


def _format_validation_error(exc: ValidationError) -> str:
    def leaves(error: ValidationError):
        if error.context:
            for child in error.context:
                yield from leaves(child)
        else:
            yield error

    def readable(error: ValidationError) -> str:
        path = ".".join(str(item) for item in error.absolute_path) or "$"
        if error.validator == "required":
            match = re.search(r"'([^']+)' is a required property", error.message)
            message = f"缺少必填欄位 {match.group(1)}" if match else error.message
        elif error.validator == "minItems" and isinstance(error.instance, list):
            message = "陣列不可為空"
        elif error.validator == "maxItems" and isinstance(error.instance, list):
            message = f"項目數量不可超過 {error.validator_value}"
        elif error.validator == "pattern":
            message = f"值不符合格式 {error.validator_value}"
        elif error.validator == "additionalProperties":
            message = "包含契約未定義的欄位"
        elif error.validator == "contains":
            message = "缺少契約要求的必填表格或區塊"
        else:
            message = error.message
        return f"{path}: {message}"

    leaf_errors = list(leaves(exc))
    # ``oneOf`` emits a const mismatch for every unrelated section variant.
    # When the correct section branch has a real content error (for example a
    # missing required table), those unrelated branch messages obscure the
    # actionable cause and previously blamed an otherwise correct section ID.
    content_errors = [
        error for error in leaf_errors
        if not (
            error.validator == "const"
            and error.absolute_path
            and str(error.absolute_path[-1]) == "section_id"
        )
    ]
    if content_errors:
        leaf_errors = content_errors
    useful = [
        error for error in leaf_errors
        if error.validator in {
            "required", "minItems", "maxItems", "minLength", "maxLength",
            "pattern", "additionalProperties", "enum", "contains",
        }
    ] or leaf_errors
    details: list[str] = []
    for error in useful:
        message = readable(error)
        if message not in details:
            details.append(message)
        if len(details) >= 8:
            break
    path = ".".join(str(item) for item in exc.absolute_path) or "$"
    suffix = "；".join(details) if details else exc.message
    return f"DocumentIR JSON Schema validation failed at {path}: {suffix}"


def _contract_alias(value: Any) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", str(value or "").casefold())


def _unique_alias_map(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    candidates: dict[str, set[str]] = {}
    for alias, identity in pairs:
        key = _contract_alias(alias)
        if key and identity:
            candidates.setdefault(key, set()).add(str(identity))
    return {
        alias: next(iter(identities))
        for alias, identities in candidates.items()
        if len(identities) == 1
    }


def _table_contract_for_headers(headers: Any, tables: list[dict]) -> dict | None:
    """Resolve a server-owned table ID from one unique header signature."""
    if not isinstance(headers, list) or not headers:
        return None
    incoming = [_contract_alias(value) for value in headers]
    matches = []
    for table in tables:
        fields = [item for item in table.get("fields", []) if item.get("field_id")]
        identities = [_contract_alias(item.get("field_id")) for item in fields]
        titles = [_contract_alias(item.get("title")) for item in fields]
        if incoming and (incoming == identities or incoming == titles):
            matches.append(table)
    return matches[0] if len(matches) == 1 else None


def _flatten_uncontracted_table(block: dict[str, Any]) -> bool:
    """Preserve model-authored cell text without inventing a template target."""
    values = [
        str(value).strip()
        for row in block.get("rows") or [] if isinstance(row, (list, tuple))
        for value in row if str(value).strip()
    ]
    if not values:
        return False
    preserved = {
        key: block[key] for key in ("source_ids", "metadata") if key in block
    }
    block.clear()
    block.update({"type": "paragraph", "text": "；".join(values), **preserved})
    return True


def _looks_like_layout_table_echo(block: dict[str, Any]) -> bool:
    """Identify a one-cell cover/layout table that the template already owns."""
    rows = block.get("rows") or []
    return (
        not any(str(value).strip() for value in (block.get("headers") or []))
        and len(rows) <= 1
        and all(isinstance(row, list) and len(row) <= 1 for row in rows)
    )


def _remove_invalid_citations(value: Any) -> tuple[Any, int]:
    if not isinstance(value, str):
        return value, 0
    removed = 0

    def replace(match: re.Match) -> str:
        nonlocal removed
        candidates = re.findall(r"\bK[0-9A-Za-z]+\b", match.group(1), re.IGNORECASE)
        if not candidates:
            return match.group(0)
        valid = [item.upper() for item in candidates if re.fullmatch(r"K[0-9A-F]{12}", item, re.I)]
        removed += len(candidates) - len(valid)
        return f"[{', '.join(valid)}]" if valid else ""

    return re.sub(r"\[([^\]]*\bK[0-9A-Za-z]+\b[^\]]*)\]", replace, value), removed


def _strip_assistant_meta_prefix(value: Any) -> tuple[Any, int]:
    """Remove model-to-user delivery chatter from a formal document block.

    Only leading sentences that contain both an assistant/action cue and a
    document-delivery cue are removed. Statements such as「根據資料，系統應…」
    remain untouched because they are document content rather than chat prose.
    """
    if not isinstance(value, str):
        return value, 0
    text = value.strip()
    removed = 0
    action_cues = (
        "我將", "我會", "我已", "將為您", "為您整理", "為您撰寫",
        "以下為", "以下提供", "可以直接", "您可以",
    )
    delivery_cues = (
        "pdf", "word", "docx", "文件", "檔案", "內容草稿", "版本",
        "輸出", "產製", "生成", "提供", "下載",
    )
    for _ in range(4):
        match = re.match(r"^\s*(.{1,420}?[。！？!?：:]|.{1,420}?\n)", text, re.DOTALL)
        if not match:
            break
        sentence = match.group(1).strip()
        folded = sentence.casefold()
        addressed = any(
            cue in sentence
            for cue in ("您要求", "您希望", "您提供", "根據您提供", "因應您的")
        )
        if not (
            any(cue in sentence for cue in action_cues)
            and any(cue in folded for cue in delivery_cues)
            and (addressed or sentence.startswith(("我", "以下", "為您")))
        ):
            break
        text = text[match.end():].lstrip()
        removed += 1
    return text, removed


def _repair_structured_payload(
    payload: dict[str, Any],
    expected_sections: list[dict],
    allowed_tables: list[dict],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Repair only contract-identical metadata omitted or aliased by a model.

    This deliberately never invents prose, table cells, or missing chapters.
    Every repair is backed by one unique server-owned section/table/field
    contract, and the complete repaired payload still has to pass JSON Schema.
    """
    repairs: list[dict[str, str]] = []
    sections = payload.get("sections")
    if isinstance(sections, list) and "schema_version" not in payload:
        payload["schema_version"] = DOCUMENT_OUTPUT_SCHEMA_VERSION
        repairs.append({"kind": "schema_version", "value": str(DOCUMENT_OUTPUT_SCHEMA_VERSION)})
    if not isinstance(sections, list):
        return payload, repairs

    section_ids = {str(item.get("section_id") or "") for item in expected_sections}
    section_aliases = _unique_alias_map(
        (alias, str(item.get("section_id") or ""))
        for item in expected_sections
        for alias in (item.get("section_id"), item.get("title"))
    )
    tables_by_id = {
        str(item.get("table_id") or ""): item for item in allowed_tables if item.get("table_id")
    }
    table_aliases = _unique_alias_map(
        (alias, str(item.get("table_id") or ""))
        for item in allowed_tables
        for alias in (item.get("table_id"), item.get("title"))
    )
    tables_by_section: dict[str, list[dict]] = {}
    for table in allowed_tables:
        tables_by_section.setdefault(str(table.get("section_id") or ""), []).append(table)

    repaired_sections = []
    for section in sections:
        if not isinstance(section, dict):
            continue
        raw_section_id = str(section.get("section_id") or "")
        if not raw_section_id and len(expected_sections) == 1:
            raw_section_id = str(expected_sections[0].get("section_id") or "")
            section["section_id"] = raw_section_id
            repairs.append({"kind": "section_id", "value": raw_section_id})
        elif raw_section_id not in section_ids:
            repaired = section_aliases.get(_contract_alias(raw_section_id))
            if repaired:
                section["section_id"] = repaired
                repairs.append({"kind": "section_alias", "from": raw_section_id, "value": repaired})
                raw_section_id = repaired
            elif section_ids:
                repairs.append({"kind": "unrequested_section_removed", "value": raw_section_id})
                continue

        repaired_sections.append(section)

        owned_tables = tables_by_section.get(str(section.get("section_id") or ""), [])
        used_table_ids: set[str] = set()
        repaired_blocks: list[dict] = []
        for block in section.get("blocks") or []:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").casefold()
            if not block_type:
                inferred = "table" if block.get("table_id") or block.get("rows") else "paragraph"
                block["type"] = inferred
                block_type = inferred
                repairs.append({"kind": "block_type_inferred", "value": inferred})
            if block_type in {"text", "body", "prose"}:
                block["type"] = "paragraph"
                repairs.append({"kind": "block_type", "from": block_type, "value": "paragraph"})
            if "text" not in block and isinstance(block.get("content"), str):
                block["text"] = block.pop("content")
                repairs.append({"kind": "block_content", "value": "text"})
            elif "content" in block:
                block.pop("content", None)
            if "source_ids" not in block and isinstance(block.get("source_id"), str):
                block["source_ids"] = [block.pop("source_id")]
                repairs.append({"kind": "source_id", "value": "source_ids"})
            elif "source_id" in block:
                block.pop("source_id", None)
            for text_key in ("text", "caption"):
                cleaned_meta, meta_removed = _strip_assistant_meta_prefix(block.get(text_key))
                if meta_removed:
                    block[text_key] = cleaned_meta
                    repairs.append({
                        "kind": "assistant_meta_removed",
                        "value": raw_section_id,
                        "count": str(meta_removed),
                    })
                cleaned, removed = _remove_invalid_citations(block.get(text_key))
                if removed:
                    block[text_key] = cleaned
                    repairs.append({"kind": "invalid_citations_removed", "value": raw_section_id})
            if block.get("type") != "table":
                allowed_keys = {"type", "block_id", "metadata", "source_ids", "text"}
                if block.get("type") == "heading":
                    allowed_keys.add("level")
                if block.get("type") == "image":
                    allowed_keys.update({"asset_name", "caption"})
                removed_empty_keys = [
                    key for key in list(block)
                    if key not in allowed_keys and block.get(key) in (None, "", [], {})
                ]
                for key in removed_empty_keys:
                    block.pop(key, None)
                if removed_empty_keys:
                    repairs.append({
                        "kind": "empty_cross_type_fields_removed",
                        "value": raw_section_id,
                        "fields": ",".join(sorted(removed_empty_keys)),
                    })
                repaired_blocks.append(block)
                continue
            if isinstance(block.get("headers"), list):
                cleaned_headers = []
                removed_count = 0
                for value in block["headers"]:
                    cleaned, removed = _remove_invalid_citations(value)
                    cleaned_headers.append(cleaned)
                    removed_count += removed
                block["headers"] = cleaned_headers
                if removed_count:
                    repairs.append({"kind": "invalid_citations_removed", "value": raw_section_id})
            if isinstance(block.get("rows"), list):
                cleaned_rows = []
                removed_count = 0
                for row in block["rows"]:
                    if not isinstance(row, list):
                        cleaned_rows.append(row)
                        continue
                    cleaned_row = []
                    for value in row:
                        cleaned, removed = _remove_invalid_citations(value)
                        cleaned_row.append(cleaned)
                        removed_count += removed
                    cleaned_rows.append(cleaned_row)
                block["rows"] = cleaned_rows
                if removed_count:
                    repairs.append({"kind": "invalid_citations_removed", "value": raw_section_id})
            if "headers" not in block and isinstance(block.get("fields"), list):
                block["headers"] = block.pop("fields")
                repairs.append({"kind": "table_fields", "value": "headers"})
            elif "fields" in block:
                block.pop("fields", None)
            raw_table_id = str(block.get("table_id") or "")
            if not raw_table_id:
                matched = _table_contract_for_headers(block.get("headers"), owned_tables)
                remaining = [
                    table for table in owned_tables
                    if str(table.get("table_id") or "") not in used_table_ids
                ]
                contract = matched or (remaining[0] if len(remaining) == 1 else None)
                raw_table_id = str((contract or {}).get("table_id") or "")
            if raw_table_id and not block.get("table_id"):
                block["table_id"] = raw_table_id
                repairs.append({"kind": "table_id", "value": raw_table_id})
            elif raw_table_id not in tables_by_id:
                repaired = table_aliases.get(_contract_alias(raw_table_id))
                if repaired:
                    block["table_id"] = repaired
                    repairs.append({"kind": "table_alias", "from": raw_table_id, "value": repaired})
                    raw_table_id = repaired
            contract = tables_by_id.get(raw_table_id)
            if contract is None:
                if _looks_like_layout_table_echo(block):
                    repairs.append({
                        "kind": "layout_table_echo_removed",
                        "value": raw_table_id or raw_section_id,
                    })
                elif _flatten_uncontracted_table(block):
                    repaired_blocks.append(block)
                    repairs.append({
                        "kind": "uncontracted_table_flattened",
                        "value": raw_table_id or raw_section_id,
                    })
                else:
                    repairs.append({
                        "kind": "empty_uncontracted_table_removed",
                        "value": raw_table_id or raw_section_id,
                    })
                continue
            used_table_ids.add(raw_table_id)
            fields = list((contract or {}).get("fields") or [])
            field_ids = [str(item.get("field_id") or "") for item in fields if item.get("field_id")]
            if not field_ids:
                repaired_blocks.append(block)
                continue
            field_aliases = _unique_alias_map(
                (alias, str(item.get("field_id") or ""))
                for item in fields
                for alias in (item.get("field_id"), item.get("title"))
            )
            headers = block.get("headers")
            if not headers and all(
                isinstance(row, list) and len(row) == len(field_ids)
                for row in (block.get("rows") or [])
            ):
                block["headers"] = field_ids
                repairs.append({"kind": "table_headers", "value": raw_table_id})
            elif isinstance(headers, list):
                mapped = [field_aliases.get(_contract_alias(value), str(value)) for value in headers]
                if mapped != headers:
                    block["headers"] = mapped
                    repairs.append({"kind": "field_aliases", "value": raw_table_id})
            normalized_rows = []
            changed_rows = False
            for row in block.get("rows") or []:
                if not isinstance(row, dict):
                    normalized_rows.append(row)
                    continue
                normalized = {
                    field_aliases.get(_contract_alias(key), str(key)): value
                    for key, value in row.items()
                }
                if set(normalized) == set(field_ids):
                    normalized_rows.append([normalized[field_id] for field_id in field_ids])
                    changed_rows = True
                else:
                    normalized_rows.append(row)
            if changed_rows:
                block["rows"] = [
                    ["" if value is None else str(value) for value in row]
                    if isinstance(row, list) else row
                    for row in normalized_rows
                ]
                repairs.append({"kind": "table_row_objects", "value": raw_table_id})
            elif isinstance(block.get("rows"), list):
                block["rows"] = [
                    ["" if value is None else str(value) for value in row]
                    if isinstance(row, list) else row
                    for row in block["rows"]
                ]
            if not block.get("rows") and not contract.get("required"):
                repairs.append({"kind": "empty_optional_table_removed", "value": raw_table_id})
                continue
            repaired_blocks.append(block)
        section["blocks"] = repaired_blocks
    payload["sections"] = repaired_sections
    return payload, repairs


def parse_structured_document_ir(
    content: str,
    *,
    expected_sections: Iterable[dict] = (),
    allowed_tables: Iterable[dict] = (),
    template_identity: str = "",
    allow_legacy_fallback: bool = False,
) -> DocumentIR:
    """Parse strict JSON DocumentIR; the flag remains only for call compatibility."""
    expected = list(expected_sections)
    allowed = list(allowed_tables)
    try:
        payload = _extract_json_object(content)
        payload, protocol_repairs = _repair_structured_payload(payload, expected, allowed)
        schema = document_ir_json_schema(expected, allowed)
        errors = sorted(
            Draft202012Validator(schema).iter_errors(payload),
            key=lambda item: tuple(str(part) for part in item.absolute_path),
        )
        if errors:
            raise ValueError(_format_validation_error(errors[0]))
        raw_sections = payload["sections"]
        section_ids = [str(item["section_id"]) for item in raw_sections]
        if len(section_ids) != len(set(section_ids)):
            raise ValueError("DocumentIR JSON contains duplicate section_id values")
        table_ids = [
            str(block["table_id"])
            for section in raw_sections
            for block in section["blocks"]
            if block["type"] == "table"
        ]
        if len(table_ids) != len(set(table_ids)):
            raise ValueError("DocumentIR JSON contains duplicate table_id values")
        document = DocumentIR.from_dict({
            "schema_version": DOCUMENT_OUTPUT_SCHEMA_VERSION,
            "template_id": template_identity,
            "sections": raw_sections,
            "metadata": {
                "model_protocol": f"document-json-v{DOCUMENT_OUTPUT_SCHEMA_VERSION}",
                "protocol_repairs": protocol_repairs,
            },
        })
        document = repair_document_ir_contract(document, allowed_tables=allowed)
        returned_ids = {section.section_id for section in document.sections}
        returned_contracts = [
            section for section in expected if str(section.get("section_id") or "") in returned_ids
        ]
        validation = validate_document_ir(
            document,
            expected_sections=returned_contracts,
            allowed_tables=allowed,
        )
        if validation["status"] == "failed":
            raise ValueError(
                "DocumentIR contract validation failed: "
                + json.dumps(validation, ensure_ascii=False, sort_keys=True)
            )
        return document
    except (ValueError, TypeError, json.JSONDecodeError, SchemaError):
        # Markdown/marker fallback is intentionally forbidden. A malformed
        # payload is retried for this section and never reaches a writer.
        raise


def parse_structured_document_ir_sections(
    content: str,
    *,
    expected_sections: Iterable[dict] = (),
    allowed_tables: Iterable[dict] = (),
    template_identity: str = "",
) -> tuple[dict[str, DocumentIR], dict[str, str]]:
    """Validate each returned section independently and preserve valid siblings.

    Local models often return several sections in one JSON payload.  One bad
    required table must not force a valid neighbouring section through another
    expensive draft/structure round trip.  This parser performs only
    deterministic contract repair, then runs the complete schema separately
    for each application-owned section.
    """
    expected = [dict(item) for item in expected_sections if item.get("section_id")]
    allowed = [dict(item) for item in allowed_tables if item.get("table_id")]
    payload = _extract_json_object(content)
    payload, _repairs = _repair_structured_payload(payload, expected, allowed)
    raw_sections = payload.get("sections")
    if not isinstance(raw_sections, list):
        error = "DocumentIR JSON 缺少 sections 陣列"
        return {}, {str(item["section_id"]): error for item in expected}

    by_id: dict[str, list[dict]] = {}
    for raw in raw_sections:
        if isinstance(raw, dict):
            by_id.setdefault(str(raw.get("section_id") or ""), []).append(raw)

    documents: dict[str, DocumentIR] = {}
    errors: dict[str, str] = {}
    for contract in expected:
        section_id = str(contract["section_id"])
        matches = by_id.get(section_id, [])
        if not matches:
            errors[section_id] = "模型 JSON 未回傳這個 section_id"
            continue
        if len(matches) > 1:
            errors[section_id] = "模型 JSON 重複回傳這個 section_id"
            continue
        owned_tables = [
            table for table in allowed
            if str(table.get("section_id") or "") == section_id
        ]
        isolated = {
            "schema_version": payload.get("schema_version", DOCUMENT_OUTPUT_SCHEMA_VERSION),
            "sections": matches,
        }
        try:
            documents[section_id] = parse_structured_document_ir(
                json.dumps(isolated, ensure_ascii=False),
                expected_sections=[contract],
                allowed_tables=owned_tables,
                template_identity=template_identity,
                allow_legacy_fallback=False,
            )
        except (ValueError, TypeError, json.JSONDecodeError, SchemaError) as exc:
            errors[section_id] = str(exc)[:1_500]
    return documents, errors


def section_complexity(section: dict) -> int:
    tables = list(section.get("tables") or [])
    fields = sum(len(table.get("fields") or []) for table in tables)
    title_weight = max(1, math.ceil(len(str(section.get("title") or "")) / 24))
    source = str(section.get("source") or "")
    locator_weight = 2 if source in {"content_control", "bookmark"} else 1
    return title_weight + len(tables) * 3 + math.ceil(fields / 5) + locator_weight


def adaptive_section_batches(
    sections: Iterable[dict],
    *,
    max_sections: int = 5,
    target_complexity: int = 12,
) -> list[list[dict]]:
    """Group small adjacent sections but isolate structurally expensive sections."""
    batches: list[list[dict]] = []
    current: list[dict] = []
    current_cost = 0
    for section in sections:
        cost = section_complexity(section)
        if current and (len(current) >= max_sections or current_cost + cost > target_complexity):
            batches.append(current)
            current, current_cost = [], 0
        if cost >= target_complexity and not current:
            batches.append([section])
            continue
        current.append(section)
        current_cost += cost
    if current:
        batches.append(current)
    return batches


@dataclass(slots=True)
class ProgressEstimator:
    total_units: int
    completed_units: int = 0
    started_at: float = field(default_factory=time.monotonic)
    samples: list[float] = field(default_factory=list)
    _last_at: float = field(default_factory=time.monotonic)

    def complete(self, units: int = 1) -> dict:
        now = time.monotonic()
        elapsed = max(0.001, now - self._last_at)
        self._last_at = now
        self.completed_units = min(self.total_units, self.completed_units + max(0, units))
        if units > 0:
            self.samples.extend([elapsed / units] * units)
            self.samples = self.samples[-40:]
        ordered = sorted(self.samples)
        median = ordered[len(ordered) // 2] if ordered else 0.0
        remaining = max(0, self.total_units - self.completed_units)
        eta = int(median * remaining) if median else None
        return {
            "completed": self.completed_units,
            "total": self.total_units,
            "elapsed_seconds": int(now - self.started_at),
            "eta_seconds": eta,
            "median_unit_seconds": round(median, 1) if median else None,
        }


def format_eta(seconds: int | None) -> str:
    if seconds is None:
        return "估算中"
    minutes = max(0, int(round(seconds / 60)))
    if minutes < 60:
        return f"約 {minutes} 分鐘"
    return f"約 {minutes // 60} 小時 {minutes % 60} 分鐘"
