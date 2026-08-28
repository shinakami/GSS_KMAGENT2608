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

from .document_ir import DocumentIR, validate_document_ir


DOCUMENT_OUTPUT_SCHEMA_VERSION = 2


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
    path = ".".join(str(item) for item in exc.absolute_path) or "$"
    return f"DocumentIR JSON Schema validation failed at {path}: {exc.message}"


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
            "metadata": {"model_protocol": f"document-json-v{DOCUMENT_OUTPUT_SCHEMA_VERSION}"},
        })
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
