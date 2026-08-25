"""Deterministic planning and structured parsing for long-document generation."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import re
import time
from typing import Iterable

from .document_ir import DocumentIR, parse_document_ir, validate_document_ir


DOCUMENT_OUTPUT_SCHEMA_VERSION = 2


def document_ir_json_schema(sections: Iterable[dict], allowed_tables: Iterable[dict] = ()) -> dict:
    section_ids = [str(item.get("section_id", "")) for item in sections if item.get("section_id")]
    table_ids = [str(item.get("table_id", "")) for item in allowed_tables if item.get("table_id")]
    block_properties = {
        "type": {"type": "string", "enum": ["heading", "paragraph", "list_item", "table", "image"]},
        "block_id": {"type": "string"},
        "text": {"type": "string"},
        "level": {"type": "integer", "minimum": 0, "maximum": 6},
        "table_id": {"type": "string", **({"enum": table_ids} if table_ids else {})},
        "headers": {"type": "array", "items": {"type": "string"}},
        "rows": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
        "asset_name": {"type": "string"},
        "caption": {"type": "string"},
        "metadata": {"type": "object"},
        "source_ids": {"type": "array", "items": {"type": "string", "pattern": "^K[0-9A-Fa-f]{12}$"}},
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "BDBU DocumentIR",
        "type": "object",
        "required": ["schema_version", "sections"],
        "additionalProperties": False,
        "properties": {
            "schema_version": {"type": "integer", "const": DOCUMENT_OUTPUT_SCHEMA_VERSION},
            "sections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["section_id", "blocks"],
                    "additionalProperties": False,
                    "properties": {
                        "section_id": {"type": "string", **({"enum": section_ids} if section_ids else {})},
                        "title": {"type": "string"},
                        "locator_type": {"type": "string"},
                        "locator_id": {"type": "string"},
                        "metadata": {"type": "object"},
                        "blocks": {
                            "type": "array",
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


def _extract_json_object(content: str) -> dict:
    text = str(content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("DocumentIR JSON root must be an object")
    return value


def parse_structured_document_ir(
    content: str,
    *,
    expected_sections: Iterable[dict] = (),
    allowed_tables: Iterable[dict] = (),
    template_identity: str = "",
    allow_legacy_fallback: bool = True,
) -> DocumentIR:
    """Parse JSON-first model output and retain a controlled legacy fallback."""
    expected = list(expected_sections)
    allowed = list(allowed_tables)
    try:
        payload = _extract_json_object(content)
        if int(payload.get("schema_version") or 0) != DOCUMENT_OUTPUT_SCHEMA_VERSION:
            raise ValueError("unsupported DocumentIR model schema version")
        raw_sections = payload.get("sections")
        if not isinstance(raw_sections, list):
            raise ValueError("DocumentIR sections must be an array")
        allowed_block_types = {"heading", "paragraph", "list_item", "table", "image"}
        for raw_section in raw_sections:
            if not isinstance(raw_section, dict) or not isinstance(raw_section.get("blocks"), list):
                raise ValueError("each DocumentIR section requires a blocks array")
            for raw_block in raw_section["blocks"]:
                if not isinstance(raw_block, dict) or raw_block.get("type") not in allowed_block_types:
                    raise ValueError("DocumentIR block has an unsupported type")
        document = DocumentIR.from_dict({
            "schema_version": 1,
            "template_id": template_identity,
            "sections": raw_sections,
            "metadata": {"model_protocol": f"document-json-v{DOCUMENT_OUTPUT_SCHEMA_VERSION}"},
        })
        expected_ids = {str(item.get("section_id", "")) for item in expected if item.get("section_id")}
        if any(section.section_id not in expected_ids for section in document.sections) and expected_ids:
            raise ValueError("DocumentIR JSON contains an unknown section_id")
        table_ids = {str(item.get("table_id", "")) for item in allowed if item.get("table_id")}
        for section in document.sections:
            for block in section.blocks:
                if block.type == "table" and block.table_id and table_ids and block.table_id not in table_ids:
                    raise ValueError("DocumentIR JSON contains an unknown table_id")
        validation = validate_document_ir(document, expected_section_ids=[])
        if not document.sections or not validation.get("blocks"):
            raise ValueError("DocumentIR JSON contains no writable blocks")
        return document
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        if not allow_legacy_fallback:
            raise
        legacy = parse_document_ir(
            content,
            expected_sections=expected,
            allowed_tables=allowed,
            template_identity=template_identity,
        )
        legacy.warnings.append({
            "code": "structured_output_legacy_fallback",
            "severity": "recoverable",
            "details": str(exc),
        })
        legacy.metadata["model_protocol"] = "legacy-marker-fallback"
        return legacy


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
