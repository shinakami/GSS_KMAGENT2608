"""Document preflight workflow separated from response generation."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable

from .chat_jobs import emit_progress
from .template_manifest import TemplateManifestStore, compile_template


@dataclass(slots=True)
class PreparedTemplates:
    templates: list[dict]
    manifests: list[dict]
    cache_hits: int


def _authoritative_section_map(item: dict, compiled) -> list[dict]:
    """Use the current manifest contract while retaining safe cached context.

    Attachment preprocessing and the durable manifest are independent caches.
    The manifest is the structural authority; otherwise an older attachment
    cache can silently re-enable layout-only tables.  Existing extracted text
    is retained only for current, writable destinations.
    """
    incoming = {
        str(section.get("section_id") or ""): section
        for section in item.get("sections", [])
        if section.get("section_id")
    }
    authoritative: list[dict] = []
    for source in compiled.manifest.get("section_map", []):
        section = deepcopy(source)
        cached = incoming.get(str(section.get("section_id") or ""), {})
        section["template_content"] = str(cached.get("template_content") or "")
        writable_ids = {
            str(table.get("table_id") or "")
            for table in section.get("tables", [])
            if table.get("table_id") and table.get("writable") is True
        }
        section["template_tables"] = {
            str(table_id): str(value)
            for table_id, value in (cached.get("template_tables") or {}).items()
            if str(table_id) in writable_ids
        }
        authoritative.append(section)
    return authoritative


def prepare_docx_templates(
    templates: list[dict],
    *,
    report: Callable[[str], None],
    manifest_directory: Path | None = None,
) -> PreparedTemplates:
    """Compile every template before the expensive model phase starts."""
    configured_directory = os.getenv("BDBU_TEMPLATE_MANIFEST_DIRECTORY", "").strip()
    manifest_root = Path(
        manifest_directory
        or configured_directory
        or (Path(__file__).resolve().parents[2] / ".bdbu_data" / "template_manifests")
    )
    store = TemplateManifestStore(manifest_root)
    prepared: list[dict] = []
    manifests: list[dict] = []
    cache_hits = 0
    for item in templates:
        source_data = item["data"]
        compiled = compile_template(source_data, item.get("name", "template.docx"), store=store)
        if not compiled.preflight.get("compatible"):
            raise ValueError(
                f"Word 範本 {item.get('name', '')} 預檢失敗，已停止正式文件產製："
                + "；".join(compiled.preflight.get("hard_errors") or [])
            )
        cache_hits += int(compiled.cache_hit)
        prepared_item = {
            **item,
            "data": compiled.data,
            "template_id": compiled.template_id,
            "preflight": dict(compiled.preflight),
            "manifest": dict(compiled.manifest),
            "sections": _authoritative_section_map(item, compiled),
        }
        prepared.append(prepared_item)
        manifests.append({
            key: value for key, value in compiled.manifest.items()
            if key not in {"section_schema", "section_map"}
        })
        emit_progress(
            report,
            "Word 範本預檢",
            8,
            f"{item.get('name', '')}：{compiled.preflight['sections']} 章、"
            f"{compiled.preflight['tables']} 個表格；狀態 {compiled.preflight['status']}；"
            f"Manifest {'快取命中' if compiled.cache_hit else '已建立'}",
        )
        if compiled.preflight.get("missing_fonts"):
            emit_progress(
                report,
                "產製前字型預檢",
                8,
                f"{item.get('name', '')}：本機缺少 "
                + "、".join(compiled.preflight.get("missing_fonts", [])),
                kind="warning",
            )
    return PreparedTemplates(prepared, manifests, cache_hits)
