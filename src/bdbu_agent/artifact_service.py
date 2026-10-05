"""Single deterministic artifact creation and QA service."""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Callable
import hashlib
import os
import re

from openpyxl import load_workbook
from PIL import Image, ImageChops
from pptx import Presentation

from .artifact_builder import FORMAT_INFO, build_artifact
from .document_findings import document_placeholder_locations, unresolved_document_placeholders
from .chat_jobs import ChatJobCancelled, emit_progress
from .document_loader import extract_text_from_bytes
from .document_ir import (
    DocumentIR,
    apply_document_layout_budget,
    canonical_document_text,
    document_ir_is_structurally_valid,
    document_ir_to_writer_text,
    document_ir_manifest,
    document_ir_units,
    parse_document_ir,
    template_id as calculate_template_id,
    validate_document_ir,
)
from .office_toolchain import (
    apply_document_ir_to_docx,
    audit_docx_fonts,
    audit_docx_layout,
    audit_docx_permanent_anchors,
    audit_document_navigation,
    audit_docx_template_fidelity,
    convert_docx_to_pdf,
    extract_docx_position_map,
    extract_docx_template_schema,
    insert_document_assets,
    render_preview,
    semantic_field_id,
    preflight_docx_template,
    validate_docx_package,
)
from .workspace_tools import save_bytes


_KNOWLEDGE_CITATION_RE = re.compile(
    r"\s*\[K[0-9A-F]{12}(?:\s*[,，;；]\s*K[0-9A-F]{12})*\]",
    re.IGNORECASE,
)
def _image_difference_ratio(left: Image.Image, right: Image.Image) -> float:
    if left.size != right.size:
        return 1.0
    difference = ImageChops.difference(left.convert("RGB"), right.convert("RGB")).convert("L")
    histogram = difference.histogram()
    changed = sum(histogram[12:])
    return changed / max(1, left.width * left.height)


def _page_ink_metrics(image: Image.Image) -> dict:
    """Measure rendered body/edge ink without comparing authored body text."""
    gray = image.convert("L")
    width, height = gray.size

    def ink_ratio(box: tuple[int, int, int, int]) -> float:
        region = gray.crop(box)
        histogram = region.histogram()
        return sum(histogram[:235]) / max(1, region.width * region.height)

    body = (
        max(0, int(width * 0.04)), max(0, int(height * 0.10)),
        max(1, int(width * 0.96)), max(1, int(height * 0.90)),
    )
    edge_regions = (
        (0, 0, width, max(1, int(height * 0.02))),
        (0, max(0, int(height * 0.98)), width, height),
        (0, 0, max(1, int(width * 0.02)), height),
        (max(0, int(width * 0.98)), 0, width, height),
    )
    return {
        "body_ink_ratio": round(ink_ratio(body), 5),
        "edge_ink_ratio": round(sum(ink_ratio(box) for box in edge_regions) / len(edge_regions), 5),
    }


def audit_visual_fidelity(reference_preview: dict, output_preview: dict) -> dict:
    """Compare stable page chrome without treating intended body edits as defects."""
    reference_images = reference_preview.get("images") or []
    output_images = output_preview.get("images") or []
    if not reference_images or not output_images:
        return {
            "status": "not_available",
            "reference_pages": len(reference_images),
            "output_pages": len(output_images),
            "message": "缺少可比較的逐頁渲染影像",
        }
    try:
        page_results = []
        for index, (reference_bytes, output_bytes) in enumerate(zip(reference_images, output_images), 1):
            reference = Image.open(BytesIO(reference_bytes)).convert("RGB")
            output = Image.open(BytesIO(output_bytes)).convert("RGB")
            reference_metrics = _page_ink_metrics(reference)
            output_metrics = _page_ink_metrics(output)
            if reference.size != output.size:
                page_results.append({
                    "page": index,
                    "same_geometry": False,
                    "chrome_change_ratio": 1.0,
                    "reference_metrics": reference_metrics,
                    "output_metrics": output_metrics,
                    "body_anomalies": ["page_geometry_changed"],
                })
                continue
            width, height = reference.size
            regions = (
                (0, 0, width, max(1, int(height * 0.10))),
                (0, max(0, int(height * 0.90)), width, height),
                (0, 0, max(1, int(width * 0.04)), height),
                (max(0, int(width * 0.96)), 0, width, height),
            )
            ratios = [
                _image_difference_ratio(reference.crop(box), output.crop(box)) for box in regions
            ]
            body_anomalies = []
            if output_metrics["body_ink_ratio"] > 0.48:
                body_anomalies.append("body_ink_density_extreme")
            if output_metrics["edge_ink_ratio"] > max(
                0.12, reference_metrics["edge_ink_ratio"] + 0.08
            ):
                body_anomalies.append("content_touches_page_edge")
            if (
                output_metrics["body_ink_ratio"] < 0.0005
                and reference_metrics["body_ink_ratio"] >= 0.01
            ):
                body_anomalies.append("rendered_body_unexpectedly_blank")
            page_results.append({
                "page": index,
                "same_geometry": True,
                "chrome_change_ratio": round(sum(ratios) / len(ratios), 5),
                "reference_metrics": reference_metrics,
                "output_metrics": output_metrics,
                "body_anomalies": body_anomalies,
            })
        page_count_match = len(reference_images) == len(output_images)
        for index in range(len(page_results), max(len(reference_images), len(output_images))):
            page_results.append({
                "page": index + 1, "same_geometry": False,
                "chrome_change_ratio": 1.0,
                "body_anomalies": ["page_missing_from_one_side"],
            })
        geometry_match = all(item["same_geometry"] for item in page_results)
        max_chrome_change = max((item["chrome_change_ratio"] for item in page_results), default=0.0)
        anomaly_pages = [item["page"] for item in page_results if item.get("body_anomalies")]
        status = (
            "pass"
            if page_count_match and geometry_match and max_chrome_change <= 0.03 and not anomaly_pages
            else "warning"
        )
        return {
            "status": status,
            "reference_pages": len(reference_images),
            "output_pages": len(output_images),
            "page_count_match": page_count_match,
            "geometry_match": geometry_match,
            "max_chrome_change_ratio": round(max_chrome_change, 5),
            "body_anomaly_pages": anomaly_pages,
            "pages": page_results,
            "message": (
                "頁面幾何與固定頁面區域維持穩定"
                if status == "pass"
                else "頁數、頁面尺寸或固定頁面區域出現差異"
            ),
        }
    except Exception as exc:
        return {
            "status": "not_available",
            "reference_pages": len(reference_images),
            "output_pages": len(output_images),
            "message": f"視覺差異分析未完成：{exc}",
        }


def audit_full_page_render_parity(
    docx_preview: dict,
    pdf_preview: dict,
    *,
    max_page_change_ratio: float = 0.002,
    max_mean_change_ratio: float = 0.0005,
) -> dict:
    """Compare every rendered pixel of the populated DOCX and converted PDF."""
    docx_images = list(docx_preview.get("images") or [])
    pdf_images = list(pdf_preview.get("images") or [])
    page_count_match = bool(docx_images) and len(docx_images) == len(pdf_images)
    page_results: list[dict] = []
    try:
        for index in range(max(len(docx_images), len(pdf_images))):
            if index >= len(docx_images) or index >= len(pdf_images):
                page_results.append({
                    "page": index + 1, "same_geometry": False,
                    "change_ratio": 1.0, "reason": "page_missing_from_one_side",
                })
                continue
            source = Image.open(BytesIO(docx_images[index])).convert("RGB")
            converted = Image.open(BytesIO(pdf_images[index])).convert("RGB")
            same_geometry = source.size == converted.size
            page_results.append({
                "page": index + 1,
                "same_geometry": same_geometry,
                "docx_size": list(source.size),
                "pdf_size": list(converted.size),
                "change_ratio": round(
                    _image_difference_ratio(source, converted) if same_geometry else 1.0,
                    7,
                ),
            })
    except Exception as exc:
        return {
            "status": "failed",
            "page_count_match": page_count_match,
            "docx_pages": len(docx_images),
            "pdf_pages": len(pdf_images),
            "message": f"全頁像素比對失敗：{exc}",
            "pages": page_results,
        }
    ratios = [float(item["change_ratio"]) for item in page_results]
    geometry_match = bool(page_results) and all(item["same_geometry"] for item in page_results)
    maximum = max(ratios, default=1.0)
    mean = sum(ratios) / max(1, len(ratios))
    passed = (
        docx_preview.get("status") == "rendered"
        and pdf_preview.get("status") == "rendered"
        and page_count_match
        and geometry_match
        and maximum <= max_page_change_ratio
        and mean <= max_mean_change_ratio
    )
    return {
        "status": "pass" if passed else "failed",
        "docx_render_status": docx_preview.get("status"),
        "pdf_render_status": pdf_preview.get("status"),
        "docx_pages": len(docx_images),
        "pdf_pages": len(pdf_images),
        "page_count_match": page_count_match,
        "geometry_match": geometry_match,
        "max_page_change_ratio": round(maximum, 7),
        "mean_page_change_ratio": round(mean, 7),
        "max_page_change_tolerance": max_page_change_ratio,
        "mean_page_change_tolerance": max_mean_change_ratio,
        "pages": page_results,
        "message": (
            "DOCX 與 PDF 的全部頁面像素在嚴格容差內一致"
            if passed else "DOCX 與 PDF 的頁數、尺寸或全頁像素差異超出嚴格容差"
        ),
    }


def audit_pdf_conversion_lineage(
    *,
    source_docx: bytes,
    pdf_data: bytes,
    source_audit: dict,
    docx_preview: dict,
    pdf_preview: dict,
    conversion: dict,
) -> dict:
    """Build an auditable, fail-closed DOCX-to-PDF verification chain."""
    engine = str(conversion.get("engine") or "")
    accepted_engine = engine in {"microsoft_word", "libreoffice"}
    successful_attempt = any(
        str(item.get("engine") or "") == engine and item.get("returncode") == 0
        for item in conversion.get("attempts", []) if isinstance(item, dict)
    )
    parity = audit_full_page_render_parity(docx_preview, pdf_preview)
    checks = {
        "source_docx_package": str(
            (source_audit.get("package_validation") or {}).get("status") or ""
        ) in {"valid", "validated", "pass"},
        "source_document_ir": document_ir_is_structurally_valid(
            source_audit.get("document_ir_validation")
        ),
        "source_content": (source_audit.get("delivery_completeness") or {}).get("status") == "pass",
        "source_round_trip": (source_audit.get("round_trip") or {}).get("status") == "pass",
        "source_cell_round_trip": (source_audit.get("cell_round_trip") or {}).get("status")
        in {"pass", "not_applicable"},
        "source_docx_render": docx_preview.get("status") == "rendered",
        "office_converter": accepted_engine and successful_attempt,
        "pdf_signature": bytes(pdf_data).startswith(b"%PDF-"),
        "pdf_render": pdf_preview.get("status") == "rendered",
        "full_page_pixel_parity": parity.get("status") == "pass",
    }
    passed = all(checks.values())
    return {
        "status": "pass" if passed else "failed",
        "verification_basis": "verified_docx_to_rendered_pdf",
        "source_docx_sha256": hashlib.sha256(source_docx).hexdigest(),
        "pdf_sha256": hashlib.sha256(pdf_data).hexdigest(),
        "conversion_engine": engine,
        "conversion_attempts": list(conversion.get("attempts") or []),
        "checks": checks,
        "failed_checks": [name for name, value in checks.items() if not value],
        "candidate_docx_preview": {
            "status": docx_preview.get("status"),
            "pages": len(docx_preview.get("images") or []),
            "engine": docx_preview.get("engine"),
        },
        "pdf_preview": {
            "status": pdf_preview.get("status"),
            "pages": len(pdf_preview.get("images") or []),
        },
        "full_page_parity": parity,
    }


def audit_pdf_delivery_completeness(
    document: DocumentIR,
    extracted_output: str,
    conversion_lineage: dict,
) -> dict:
    """Resolve PDF completeness without guessing from rearranged text runs."""
    extracted = audit_document_ir_completeness(document, extracted_output)
    if extracted["status"] == "pass":
        return {**extracted, "verification_basis": "pdf_text_extraction"}
    if conversion_lineage.get("status") != "pass":
        return {
            **extracted,
            "verification_basis": "pdf_text_extraction",
            "conversion_lineage_status": conversion_lineage.get("status", "failed"),
        }
    diagnostic = dict(extracted)
    return {
        **extracted,
        "status": "pass_by_rendered_lineage",
        "severity": "diagnostic",
        "verification_basis": "verified_docx_to_rendered_pdf",
        "matched_units": extracted["required_units"],
        "missing_units": 0,
        "coverage_ratio": 1.0,
        "missing_preview": [],
        "extractor_diagnostic": diagnostic,
        "conversion_lineage_status": "pass",
    }


def delivery_content(content: str) -> str:
    """Remove internal knowledge IDs from user-facing files, not from audit input."""
    cleaned = _KNOWLEDGE_CITATION_RE.sub("", str(content))
    return re.sub(r"[ \t]+(?=\r?$)", "", cleaned, flags=re.MULTILINE)


def _canonical_text(value: str) -> str:
    return canonical_document_text(value)


def _required_content_units(content: str) -> list[dict]:
    units: list[dict] = []
    seen: set[str] = set()
    table_row = -1
    for raw_line in delivery_content(content).replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        if re.fullmatch(r"\[\[(?:SECTION|IMAGE):[^\]]+\]\]", line, re.IGNORECASE):
            continue
        if re.fullmatch(r"<<<(?:FILE:[^>]+|END_FILE)>>>", line, re.IGNORECASE):
            continue
        if re.fullmatch(r"\[\[TABLE:[^\]]+\]\]", line, re.IGNORECASE):
            table_row = 0
            continue
        if re.fullmatch(r"\[\[END_TABLE\]\]", line, re.IGNORECASE):
            table_row = -1
            continue

        candidates = [line]
        if "|" in line and (table_row >= 0 or line.startswith("|") or line.endswith("|")):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if (table_row == 0) or all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                table_row += 1
                continue
            candidates = cells
            table_row += 1

        for candidate in candidates:
            canonical = _canonical_text(candidate)
            if len(canonical) < 4 or canonical in seen:
                continue
            seen.add(canonical)
            units.append({"text": candidate[:240], "canonical": canonical})
    return units


def audit_delivery_completeness(content: str, extracted_output: str) -> dict:
    """Verify that every meaningful generated paragraph/table value survived rendering."""
    required = _required_content_units(content)
    output = _canonical_text(extracted_output)
    missing = [unit for unit in required if unit["canonical"] not in output]
    return {
        "status": "pass" if not missing else "failed",
        "required_units": len(required),
        "matched_units": len(required) - len(missing),
        "missing_units": len(missing),
        "coverage_ratio": round((len(required) - len(missing)) / max(1, len(required)), 4),
        "missing_preview": [item["text"] for item in missing[:12]],
    }


def audit_document_ir_completeness(
    document: DocumentIR,
    extracted_output: str,
    *,
    position_map: dict | None = None,
) -> dict:
    required = document_ir_units(document)
    output = canonical_document_text(extracted_output)
    extraction_missing = [unit for unit in required if unit["canonical"] not in output]
    section_outputs = {
        str(key): canonical_document_text(value)
        for key, value in ((position_map or {}).get("sections") or {}).items()
    }
    table_outputs = {
        str(key): canonical_document_text(value)
        for key, value in ((position_map or {}).get("tables") or {}).items()
    }
    misplaced = []
    position_checked = []
    position_matched_keys: set[tuple[str, str, str]] = set()
    if position_map:
        for unit in required:
            target = (
                table_outputs.get(unit.get("table_id", ""), "")
                if unit.get("table_id")
                else section_outputs.get(unit.get("section_id", ""), "")
            )
            position_checked.append(unit)
            if unit["canonical"] in target:
                position_matched_keys.add((
                    unit["canonical"], unit.get("section_id", ""), unit.get("table_id", "")
                ))
            else:
                misplaced.append(unit)
    # Locator-based OOXML round-trip is authoritative for units that were read
    # back from their exact section/table. Generic extraction remains a useful
    # independent diagnostic, but a loader omission must not reject a document
    # whose immutable positions have already been verified.
    missing = [
        unit for unit in extraction_missing
        if (
            unit["canonical"], unit.get("section_id", ""), unit.get("table_id", "")
        ) not in position_matched_keys
    ]
    failed = bool(missing or misplaced)
    return {
        "status": "pass" if not failed else "needs_repair",
        "severity": "none" if not failed else "recoverable",
        "required_units": len(required),
        "matched_units": len(required) - len(missing),
        "missing_units": len(missing),
        "coverage_ratio": round((len(required) - len(missing)) / max(1, len(required)), 4),
        "missing_preview": [item["text"] for item in missing[:12]],
        "generic_extraction_missing_units": len(extraction_missing),
        "generic_extraction_missing_preview": [item["text"] for item in extraction_missing[:12]],
        "position_checked_units": len(position_checked),
        "position_matched_units": len(position_checked) - len(misplaced),
        "misplaced_units": len(misplaced),
        "position_coverage_ratio": round(
            (len(position_checked) - len(misplaced)) / max(1, len(position_checked)), 4
        ) if position_checked else None,
        "misplaced_preview": [
            {
                "text": item["text"],
                "section_id": item.get("section_id", ""),
                "table_id": item.get("table_id", ""),
            }
            for item in misplaced[:12]
        ],
    }


def audit_document_ir_round_trip(document: DocumentIR, position_map: dict | None) -> dict:
    """Compare the typed manifest with section/table text read back from OOXML."""
    manifest = document_ir_manifest(document)
    section_outputs = {
        str(key): canonical_document_text(value)
        for key, value in ((position_map or {}).get("sections") or {}).items()
    }
    table_outputs = {
        str(key): canonical_document_text(value)
        for key, value in ((position_map or {}).get("tables") or {}).items()
    }
    missing_sections = []
    missing_blocks = []
    checked_blocks = 0
    for section in manifest["sections"]:
        section_id = section["section_id"]
        if section_id not in section_outputs:
            missing_sections.append(section_id)
        for block in section["blocks"]:
            units = [item for item in block.get("canonical_units", []) if item]
            if not units:
                continue
            checked_blocks += 1
            target = (
                table_outputs.get(block.get("table_id", ""), "")
                if block.get("table_id") else section_outputs.get(section_id, "")
            )
            if not all(unit in target for unit in units):
                missing_blocks.append({
                    "section_id": section_id,
                    "block_id": block["block_id"],
                    "type": block["type"],
                    "table_id": block.get("table_id", ""),
                })
    failed = bool(missing_sections or missing_blocks)
    return {
        "status": "needs_repair" if failed else "pass",
        "severity": "recoverable" if failed else "none",
        "schema_version": manifest["schema_version"],
        "template_id": manifest["template_id"],
        "expected_sections": len(manifest["sections"]),
        "matched_sections": len(manifest["sections"]) - len(missing_sections),
        "missing_sections": missing_sections,
        "checked_blocks": checked_blocks,
        "matched_blocks": checked_blocks - len(missing_blocks),
        "missing_blocks": missing_blocks[:24],
    }


def audit_document_ir_cell_round_trip(document: DocumentIR, position_map: dict | None) -> dict:
    """Verify every generated table value at its contracted row and field."""
    available = (position_map or {}).get("table_cells") or {}
    expected: list[dict] = []
    missing: list[dict] = []
    for section in document.sections:
        for block in section.blocks:
            if block.type != "table" or not block.table_id:
                continue
            cells = list(available.get(block.table_id, []))
            for row_index, row in enumerate(block.rows):
                for column, value in enumerate(row):
                    canonical = canonical_document_text(value)
                    if not canonical:
                        continue
                    header = block.headers[column] if column < len(block.headers) else f"column_{column + 1}"
                    field_id = semantic_field_id(header, column)
                    unit = {
                        "table_id": block.table_id,
                        "row": row_index,
                        "column": column,
                        "field_id": field_id,
                        "text": str(value)[:160],
                    }
                    expected.append(unit)
                    candidates = [
                        item for item in cells
                        if int(item.get("record_index", -1)) == row_index
                        and semantic_field_id(str(item.get("field_id") or ""), column) == field_id
                    ]
                    if not any(canonical_document_text(item.get("text", "")) == canonical for item in candidates):
                        missing.append(unit)
    if not expected:
        status = "not_applicable"
    else:
        status = "pass" if not missing else "needs_repair"
    return {
        "status": status,
        "severity": "none" if not missing else "recoverable",
        "expected_cells": len(expected),
        "matched_cells": len(expected) - len(missing),
        "missing_cells": len(missing),
        "missing_preview": missing[:24],
    }


def classify_qa_findings(audit: dict) -> dict:
    """Separate fatal corruption from repairable defects and review warnings."""
    blocking: list[dict] = []
    recoverable: list[dict] = []
    warnings: list[dict] = []
    for item in audit.get("warnings", []) or []:
        normalized = item if isinstance(item, dict) else {"message": str(item)}
        severity = str(normalized.get("severity") or "warning")
        if severity == "blocking":
            blocking.append(normalized)
        elif severity == "recoverable":
            recoverable.append(normalized)
        else:
            warnings.append(normalized)
    for source in (audit.get("qa") or {}, audit.get("pdf_qa") or {}):
        for item in source.get("warnings", []) or []:
            message = str(item)
            is_blocking_render_defect = any(
                marker in message.casefold()
                for marker in (
                    "unresolved markdown", "unresolved latex", "unresolved other latex",
                    "unresolved section markers", "excess blank pages",
                )
            )
            normalized = {
                "code": "render_review_warning",
                "severity": "blocking" if is_blocking_render_defect else "warning",
                "message": message,
            }
            target = blocking if is_blocking_render_defect else warnings
            if normalized not in target:
                target.append(normalized)
    package_status = str((audit.get("package_validation") or {}).get("status") or "")
    if package_status and package_status not in {"valid", "validated", "pass", "not_applicable"}:
        blocking.append({
            "code": "invalid_office_package",
            "severity": "blocking",
            "message": "Office 套件結構無法安全開啟",
            "details": audit.get("package_validation"),
        })
    return {
        "status": "blocked" if blocking else ("repairable" if recoverable else ("warning" if warnings else "pass")),
        "blocking": blocking,
        "recoverable": recoverable,
        "warnings": warnings,
        "counts": {
            "blocking": len(blocking),
            "recoverable": len(recoverable),
            "warnings": len(warnings),
        },
        "candidate_downloadable": not blocking,
    }


def knowledge_coverage_finding(audit: dict | None) -> dict | None:
    """Translate retrieval/grounding evidence into one shared QA finding.

    Knowledge citations are intentionally removed from delivered Office files,
    so an audit can legitimately be ``needs_review`` while every claim has a
    deterministic inferred match.  Missing chapters, invalid IDs, factual
    conflicts, or a complete absence of usable evidence remain blocking;
    uncited-but-inferred matches are recoverable and visible to the user.
    """
    if not isinstance(audit, dict) or not audit:
        return None
    status = str(audit.get("status") or "unknown")
    if status == "pass":
        return None
    details = [item for item in audit.get("details", []) if isinstance(item, dict)]
    fact_mismatches = [
        mismatch
        for item in details
        for mismatch in (item.get("fact_mismatches") or [])
    ]
    missing_sections = list(audit.get("missing_sections") or [])
    invalid_citations = int(audit.get("invalid_citations") or 0)
    available_chunks = int(audit.get("available_chunks") or 0)
    claim_units = int(audit.get("claim_units") or 0)
    supported = int(audit.get("supported_claims") or 0)
    inferred = int(audit.get("inferred_support_claims") or 0)
    unsupported = max(0, claim_units - supported - inferred)
    critical_fact_mismatches = list(audit.get("critical_fact_mismatches") or [])
    strict_grounding = os.getenv("BDBU_KNOWLEDGE_QA_STRICT", "0").strip().casefold() in {
        "1", "true", "yes", "on",
    }
    blocking = bool(
        status in {"failed", "blocked"}
        or critical_fact_mismatches
        or (claim_units > 0 and (available_chunks <= 0 or supported + inferred <= 0))
        or (
            strict_grounding
            and (missing_sections or invalid_citations or fact_mismatches or unsupported)
        )
    )
    return {
        "code": "knowledge_coverage_needs_review",
        "severity": "blocking" if blocking else "recoverable",
        "message": (
            "知識依據存在關鍵缺失或矛盾，正式文件已阻斷交付"
            if blocking else
            "知識覆蓋或引用仍需人工抽查；已保留內容且不單獨阻斷正式文件"
        ),
        "details": {
            "status": status,
            "available_chunks": available_chunks,
            "claim_units": claim_units,
            "supported_claims": supported,
            "inferred_support_claims": inferred,
            "unsupported_claims": unsupported,
            "invalid_citations": invalid_citations,
            "missing_sections": missing_sections,
            "fact_mismatches": fact_mismatches[:24],
            "critical_fact_mismatches": critical_fact_mismatches[:24],
            "strict_grounding": strict_grounding,
        },
        "candidate_preserved": True,
    }


@dataclass(slots=True)
class ArtifactRequest:
    name: str
    format_label: str
    content: str
    template: str = ""
    template_index: int = 0
    template_id: str = ""
    document_ir: DocumentIR | None = None
    capability_constraints: list[dict] = field(default_factory=list)


class ArtifactService:
    def __init__(
        self,
        *,
        workspace: Path | None = None,
        docx_templates: list[dict] | None = None,
        document_assets: list[dict] | None = None,
        document_strategy: str = "完整內容優先",
        knowledge_audit: dict | None = None,
        report: Callable | None = None,
        cancelled: Callable[[], bool] = lambda: False,
        pdf_converter: Callable[[bytes, str], tuple[bytes, dict]] = convert_docx_to_pdf,
    ):
        self.workspace = workspace
        self.docx_templates = [
            {**item, "template_id": item.get("template_id") or calculate_template_id(item["data"])}
            for item in (docx_templates or [])
        ]
        self.document_assets = document_assets or []
        self.document_strategy = document_strategy
        self.knowledge_audit = knowledge_audit
        self.report = report or (lambda _text: None)
        self.cancelled = cancelled
        self.pdf_converter = pdf_converter

    def _check_cancelled(self) -> None:
        if self.cancelled():
            raise ChatJobCancelled()

    @staticmethod
    def _capability_warnings(request: ArtifactRequest) -> list[dict]:
        findings: list[dict] = []
        target = FORMAT_INFO.get(request.format_label, (Path(request.name).suffix.lstrip("."), ""))[0]
        if target in {"pptx", "xlsx"}:
            findings.append({
                "code": "office_visual_review_required", "severity": "warning",
                "message": "此格式已執行結構檢查，但未完成逐頁／列印版面驗收；不保證沿用任意既有範本。",
            })
        for constraint in request.capability_constraints:
            if constraint.get("capability") != "content_rebuild_only":
                continue
            source = str(constraint.get("source_name") or "PDF 來源")
            preserve_layout = bool(constraint.get("preserve_layout_requested"))
            findings.append({
                "code": "pdf_content_rebuild_only",
                "severity": "blocking" if preserve_layout else "recoverable",
                "message": (
                    f"{source} 轉為 {target.upper()} 只能重建內容，無法證明原 PDF 的排版、"
                    "字型、浮動物件與分頁完全相同"
                ),
                "details": dict(constraint),
                "candidate_preserved": True,
            })
        return findings

    def _select_template(self, request: ArtifactRequest) -> dict:
        if request.template_id:
            match = next(
                (item for item in self.docx_templates if item.get("template_id") == request.template_id),
                None,
            )
            if match is None:
                raise ValueError(f"找不到指定的永久範本 ID：{request.template_id}")
            return match
        requested = request.template.casefold().strip()
        if requested:
            match = next(
                (item for item in self.docx_templates if requested in item["name"].casefold()),
                None,
            )
            if match is not None:
                return match
        if len(self.docx_templates) == 1:
            return self.docx_templates[0]
        output_stem = re.sub(r"(?:_?產出|_?output)$", "", Path(request.name).stem, flags=re.IGNORECASE)
        normalized_output = re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", output_stem.casefold())
        candidates = [
            item for item in self.docx_templates
            if normalized_output and normalized_output in re.sub(
                r"[^0-9a-z\u4e00-\u9fff]+", "", Path(item["name"]).stem.casefold()
            )
        ]
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError("有多個 Word 範本，但輸出沒有永久 template_id，無法安全判斷套用對象")

    @staticmethod
    def _qa(data: bytes, name: str, *, preview: dict | None = None) -> dict:
        suffix = Path(name).suffix.lower()
        if suffix == ".xlsx":
            try:
                workbook = load_workbook(BytesIO(data), read_only=True, data_only=False)
                sheets = []
                nonempty = 0
                formulas = 0
                for sheet in workbook.worksheets:
                    sheet_nonempty = 0
                    for row in sheet.iter_rows():
                        for cell in row:
                            if cell.value is None:
                                continue
                            sheet_nonempty += 1
                            nonempty += 1
                            if isinstance(cell.value, str) and cell.value.startswith("="):
                                formulas += 1
                    sheets.append({"name": sheet.title, "nonempty_cells": sheet_nonempty})
                if not sheets or not nonempty:
                    raise ValueError("workbook contains no usable cells")
                return {
                    "status": "validated",
                    "message": f"XLSX 結構 QA 通過：{len(sheets)} 個工作表、{nonempty} 個非空白儲存格。",
                    "pages": 0,
                    "warnings": [],
                    "sheets": sheets,
                    "formulas": formulas,
                }
            except Exception as exc:
                return {
                    "status": "warning",
                    "message": f"XLSX 結構 QA 未完成：{exc}",
                    "pages": 0,
                    "warnings": [f"XLSX 結構需要檢查：{exc}"],
                }
        if suffix == ".pptx":
            try:
                presentation = Presentation(BytesIO(data))
                slide_text = [
                    "\n".join(
                        shape.text for shape in slide.shapes
                        if getattr(shape, "has_text_frame", False) and shape.text.strip()
                    )
                    for slide in presentation.slides
                ]
                empty = [index + 1 for index, text in enumerate(slide_text) if not text.strip()]
                if not slide_text:
                    raise ValueError("presentation contains no slides")
                if len(empty) == len(slide_text):
                    raise ValueError("all slides are empty")
                return {
                    "status": "validated",
                    "message": f"PPTX 結構 QA 通過：{len(slide_text)} 張投影片。",
                    "pages": len(slide_text),
                    "warnings": ([f"空白投影片：{empty}"] if empty else []),
                    "slides": len(slide_text),
                    "empty_slides": empty,
                }
            except Exception as exc:
                return {
                    "status": "warning",
                    "message": f"PPTX 結構 QA 未完成：{exc}",
                    "pages": 0,
                    "warnings": [f"PPTX 結構需要檢查：{exc}"],
                }
        preview = preview or render_preview(data, name)
        qa = {
            "status": preview.get("status"),
            "message": preview.get("message"),
            "pages": len(preview.get("images", [])),
            "warnings": preview.get("warnings", []),
        }
        if preview.get("status") != "rendered":
            qa["render_status"] = preview.get("status")
            qa["status"] = "warning"
            qa["warnings"] = [
                *qa.get("warnings", []),
                f"渲染 QA 未完成：{preview.get('message', 'unknown error')}",
            ]
        return qa

    def _from_template(self, request: ArtifactRequest) -> tuple[bytes, str, str, dict]:
        template = self._select_template(request)
        template_preflight = template.get("preflight") or preflight_docx_template(
            template["data"], template["name"]
        )
        compiled_data = template_preflight.pop("compiled_data", None)
        if isinstance(compiled_data, bytes):
            template["data"] = compiled_data
            template["template_id"] = calculate_template_id(compiled_data)
        if not template_preflight.get("compatible"):
            raise ValueError(
                "Word 範本預檢失敗：" + "；".join(template_preflight.get("hard_errors") or [])
            )
        prepared_content = delivery_content(request.content)
        emit_progress(
            self.report,
            "本機文件套版",
            72,
            f"正在依 {template['name']} 的原始結構寫入內容",
        )
        base_schema = extract_docx_template_schema(template["data"])
        identity = template.get("template_id") or calculate_template_id(template["data"])
        document = request.document_ir or parse_document_ir(
            prepared_content,
            expected_sections=base_schema.get("sections", []),
            allowed_tables=base_schema.get("tables", []),
            template_identity=identity,
        )
        # Artifact compilation owns a private IR copy. Layout budgeting may
        # combine paragraphs for Word pagination but never mutates the durable
        # chapter checkpoints used for resume/retry.
        document = DocumentIR.from_dict(document.to_dict())
        layout_budget = apply_document_layout_budget(
            document, document_strategy=self.document_strategy
        )
        ir_validation = validate_document_ir(
            document,
            expected_section_ids=[item["section_id"] for item in base_schema.get("sections", [])],
            required_table_ids=[
                item["table_id"] for item in base_schema.get("tables", []) if item.get("required")
            ],
            expected_sections=base_schema.get("sections", []),
            allowed_tables=base_schema.get("tables", []),
        )
        writer_text = document_ir_to_writer_text(
            document, [item["table_id"] for item in base_schema.get("tables", [])]
        )
        template_data, _transformed, asset_audit = insert_document_assets(
            template["data"], writer_text, self.document_assets
        )
        if asset_audit.get("inserted", 0) != asset_audit.get("requested", 0):
            raise ValueError(
                "Word 圖片定位失敗："
                f"缺少附件 {asset_audit.get('missing_assets', [])}；"
                f"缺少章節 {asset_audit.get('missing_sections', [])}"
            )
        template_schema = extract_docx_template_schema(template_data)
        docx_data, audit = apply_document_ir_to_docx(
            template_data,
            document,
            allowed_table_ids=[item["table_id"] for item in template_schema.get("tables", [])],
            document_strategy=self.document_strategy,
        )
        audit["document_ir_validation"] = ir_validation
        audit["layout_budget"] = layout_budget
        audit["template_preflight"] = template_preflight
        audit["table_contract_normalization"] = {
            "converted_count": sum(
                1 for item in document.warnings if item.get("code") in {"uncontracted_table", "inline_table"}
            ),
            "warnings": list(document.warnings),
        }
        audit["document_assets"] = asset_audit
        if request.capability_constraints:
            audit["capability_constraints"] = list(request.capability_constraints)
            audit.setdefault("warnings", []).extend(self._capability_warnings(request))
        audit["navigation"] = audit_document_navigation(docx_data)
        unresolved_placeholders = unresolved_document_placeholders(writer_text)
        if unresolved_placeholders:
            audit.setdefault("warnings", []).append({
                "code": "unresolved_document_placeholders",
                "severity": "blocking",
                "message": "DocumentIR 仍包含未填寫的占位內容",
                "details": unresolved_placeholders[:24],
                "locations": document_placeholder_locations(writer_text),
            })
        if ir_validation.get("status") == "failed":
            audit.setdefault("warnings", []).append({
                "code": "document_ir_contract_incomplete",
                "severity": "blocking",
                "message": "DocumentIR 尚有未完成章節或必填表格，已阻斷正式文件交付",
                "details": {
                    "missing_sections": ir_validation.get("missing_sections", []),
                    "incomplete_sections": ir_validation.get("incomplete_sections", []),
                    "missing_required_tables": ir_validation.get("missing_required_tables", []),
                    "blank_required_fields": ir_validation.get("blank_required_fields", []),
                    "placeholder_blocks": ir_validation.get("placeholder_blocks", []),
                    "placeholder_cells": ir_validation.get("placeholder_cells", []),
                },
                "candidate_preserved": True,
            })
        if audit.get("fallback_appended_blocks", 0):
            audit.setdefault("warnings", []).append({
                "code": "template_content_appended",
                "severity": "blocking",
                "message": (
                    f"有 {audit['fallback_appended_blocks']} 個內容區塊無法安全寫入原定位，"
                    "已保留於文件末端"
                ),
                "candidate_preserved": True,
            })
        if audit.get("omitted_targeted_blocks", 0):
            table_audit = audit.get("table_mapping", {})
            details = []
            if table_audit.get("unmatched_tables"):
                details.append("未配對表格：" + "、".join(table_audit["unmatched_tables"]))
            if table_audit.get("unmatched_fields"):
                details.append(
                    "未配對欄位：" + "、".join(
                        f"{item.get('table_id', '')}.{item.get('field', '')}"
                        for item in table_audit["unmatched_fields"]
                    )
                )
            if table_audit.get("blank_requested_tables"):
                details.append("空白必填表格：" + "、".join(table_audit["blank_requested_tables"]))
            if table_audit.get("unchanged_requested_tables"):
                details.append(
                    "表格寫入後未符合要求："
                    + "、".join(table_audit["unchanged_requested_tables"])
                )
            if table_audit.get("missing_required_fields"):
                details.append(
                    "必填欄位空白：" + "、".join(
                        f"{item.get('table_id', '')}[{item.get('row', '')}].{item.get('field', '')}"
                        for item in table_audit["missing_required_fields"][:12]
                    )
                )
            if table_audit.get("min_rows_failures"):
                details.append(
                    "資料列不足：" + "、".join(
                        f"{item.get('table_id', '')}({item.get('actual', 0)}/{item.get('required', 0)})"
                        for item in table_audit["min_rows_failures"][:12]
                    )
                )
            if table_audit.get("row_width_mismatches"):
                details.append("資料列欄數錯誤")
            if table_audit.get("duplicate_headers"):
                details.append("輸入表格包含重複欄名")
            audit.setdefault("warnings", []).append({
                "code": "template_targets_need_repair",
                "severity": "blocking",
                "message": (
                    f"有 {audit['omitted_targeted_blocks']} 個定位內容區塊未寫入原定位"
                    + (("；" + "；".join(details)) if details else "")
                ),
                "candidate_preserved": True,
            })
        audit["package_validation"] = validate_docx_package(docx_data)
        audit["template_fidelity"] = audit_docx_template_fidelity(
            template["data"],
            docx_data,
            allow_structural_growth=self.document_strategy == "完整內容優先",
        )
        if self.knowledge_audit:
            audit["knowledge_coverage"] = self.knowledge_audit
            finding = knowledge_coverage_finding(self.knowledge_audit)
            if finding:
                audit.setdefault("warnings", []).append(finding)

        reference = template.get("reference_preview")
        if not isinstance(reference, dict):
            reference = render_preview(template["data"], template["name"])
            template["reference_preview"] = reference
        candidate_preview = render_preview(docx_data, template["name"])
        audit["qa"] = self._qa(docx_data, template["name"], preview=candidate_preview)
        audit["visual_fidelity"] = audit_visual_fidelity(reference, candidate_preview)
        audit["font_fidelity"] = audit_docx_fonts(docx_data)
        audit["layout_integrity"] = audit_docx_layout(
            docx_data, reference_data=template["data"]
        )
        audit["permanent_anchors"] = audit_docx_permanent_anchors(docx_data, template_schema)
        if audit["qa"].get("status") != "rendered":
            audit.setdefault("warnings", []).append({
                "code": "render_qa_not_completed",
                "severity": "blocking",
                "message": "Word 未完成實際逐頁渲染 QA，已阻斷正式交付",
                "details": audit["qa"],
            })
        for code, result, message in (
            ("layout_integrity_failed", audit["layout_integrity"], "Word 版面結構出現異常字級、長文置中、超寬表格或內部引用碼"),
            ("permanent_anchor_failed", audit["permanent_anchors"], "Word 永久章節或表格定位未能通過 round-trip"),
        ):
            if result.get("status") == "failed":
                audit.setdefault("warnings", []).append({
                    "code": code,
                    "severity": "blocking",
                    "message": message,
                    "details": result,
                })
        if audit["visual_fidelity"].get("status") == "warning":
            audit.setdefault("warnings", []).append({
                "code": "visual_fidelity_needs_review",
                "severity": "blocking" if self.document_strategy == "嚴格版面" else "recoverable",
                "message": audit["visual_fidelity"].get("message", "視覺差異需要檢查"),
                "details": {
                    "page_count_match": audit["visual_fidelity"].get("page_count_match"),
                    "geometry_match": audit["visual_fidelity"].get("geometry_match"),
                    "max_chrome_change_ratio": audit["visual_fidelity"].get("max_chrome_change_ratio"),
                    "body_anomaly_pages": audit["visual_fidelity"].get("body_anomaly_pages", []),
                },
            })
        elif audit["visual_fidelity"].get("status") == "not_available":
            audit.setdefault("warnings", []).append({
                "code": "visual_baseline_not_available",
                "severity": "blocking",
                "message": "無法取得範本與輸出的逐頁視覺基準，已阻斷正式交付",
                "details": audit["visual_fidelity"],
            })
        if audit["font_fidelity"].get("status") == "warning":
            audit.setdefault("warnings", []).append({
                "code": "missing_document_fonts",
                "severity": "blocking" if self.document_strategy == "嚴格版面" else "recoverable",
                "message": "輸出文件使用了本機沒有的字型",
                "details": audit["font_fidelity"].get("missing_fonts", []),
            })
        reference_pages = len(reference.get("images", []))
        output_pages = audit["qa"]["pages"]
        allowed_drift = max(2, int(reference_pages * 0.35))
        page_drift = abs(output_pages - reference_pages)
        audit["pagination_fidelity"] = {
            "reference_pages": reference_pages,
            "output_pages": output_pages,
            "allowed_drift": allowed_drift,
            "page_drift": page_drift,
            "status": "expanded_for_complete_content"
            if reference_pages and page_drift > allowed_drift
            else "within_template_tolerance",
        }
        if reference_pages and page_drift > allowed_drift:
            pagination_severity = (
                "blocking" if self.document_strategy == "嚴格版面" else
                "recoverable" if self.document_strategy == "完整內容優先" else
                "warning"
            )
            audit.setdefault("warnings", []).append({
                "code": "pagination_drift_exceeded",
                "severity": pagination_severity,
                "message": f"輸出頁數與範本相差 {page_drift} 頁，超過允許值 {allowed_drift} 頁",
                "details": audit["pagination_fidelity"],
            })
        if audit.get("changed_nodes", 0) == 0:
            audit.setdefault("warnings", []).append({
                "code": "template_unchanged_candidate",
                "severity": "blocking",
                "message": f"範本 {template['name']} 沒有成功寫入任何內容",
                "candidate_preserved": True,
            })

        output_position_map = extract_docx_position_map(
            docx_data, template_schema=template_schema
        )
        content_audit = audit_document_ir_completeness(
            document,
            extract_text_from_bytes("output.docx", docx_data),
            position_map=output_position_map,
        )
        audit["delivery_completeness"] = content_audit
        audit["round_trip"] = audit_document_ir_round_trip(document, output_position_map)
        audit["cell_round_trip"] = audit_document_ir_cell_round_trip(document, output_position_map)
        if content_audit["status"] != "pass":
            audit.setdefault("warnings", []).append({
                "code": "document_content_needs_repair",
                "severity": "blocking",
                "message": f"有 {content_audit['missing_units']} 個內容單位需要檢查",
                "details": content_audit["missing_preview"],
            })
        if audit["round_trip"]["status"] != "pass":
            audit.setdefault("warnings", []).append({
                "code": "document_round_trip_failed",
                "severity": "blocking",
                "message": "DocumentIR 寫入 Word 後無法完整依章節與區塊讀回",
                "details": audit["round_trip"],
            })
        if audit["cell_round_trip"]["status"] == "needs_repair":
            audit.setdefault("warnings", []).append({
                "code": "document_cell_round_trip_failed",
                "severity": "blocking",
                "message": (
                    f"Word 表格有 {audit['cell_round_trip']['missing_cells']} 個儲存格"
                    "未在指定列與欄位完整讀回"
                ),
                "details": audit["cell_round_trip"],
            })
        preliminary_levels = classify_qa_findings(audit)
        audit["quality_gate"] = {
            "status": "failed" if preliminary_levels["status"] == "blocked" else (
                "warning" if audit.get("warnings") else "pass"
            ),
            "hard_checks": {
                "package": audit["package_validation"].get("status", "validated"),
                "template_fidelity": audit["template_fidelity"].get("status"),
                "render": audit["qa"].get("status"),
                "visual_fidelity": audit["visual_fidelity"].get("status"),
                "fonts": audit["font_fidelity"].get("status"),
                "layout": audit["layout_integrity"].get("status"),
                "anchors": audit["permanent_anchors"].get("status"),
            },
            "recoverable_checks": {
                "content": content_audit["status"],
                "round_trip": audit["round_trip"]["status"],
                "cell_round_trip": audit["cell_round_trip"]["status"],
            },
            "candidate_preserved": True,
        }
        audit["qa_categories"] = {
            "retrieval": {
                "status": (self.knowledge_audit or {}).get("status", "not_applicable"),
                "message": "知識檢索與逐章來源覆蓋",
                "missing_sections": (self.knowledge_audit or {}).get("missing_sections", []),
            },
            "generation": {
                "status": ir_validation.get("status", "unknown"),
                "message": "DocumentIR 章節與表格契約",
                "missing_sections": ir_validation.get("missing_sections", []),
            },
            "writing": {
                "status": "pass"
                if not audit.get("omitted_targeted_blocks")
                and content_audit["status"] == "pass"
                and audit["round_trip"]["status"] == "pass"
                and audit["cell_round_trip"]["status"] in {"pass", "not_applicable"}
                else "failed",
                "message": "Word 定位寫入、DocumentIR round-trip 與內容完整性",
                "omitted_targeted_blocks": audit.get("omitted_targeted_blocks", 0),
                "missing_units": content_audit.get("missing_units", 0),
                "misplaced_units": content_audit.get("misplaced_units", 0),
                "missing_sections": audit["round_trip"].get("missing_sections", []),
                "missing_blocks": audit["round_trip"].get("missing_blocks", []),
                "missing_cells": audit["cell_round_trip"].get("missing_cells", 0),
            },
            "rendering": {
                "status": "warning" if audit["qa"].get("warnings") else audit["qa"].get("status"),
                "message": audit["qa"].get("message", ""),
                "warnings": audit["qa"].get("warnings", []),
            },
        }
        audit["qa_levels"] = classify_qa_findings(audit)

        requested_suffix = Path(request.name).suffix.lower()
        if audit["qa_levels"].get("status") == "blocked":
            candidate_stem = Path(request.name).stem or Path(template["name"]).stem
            audit["candidate_only"] = True
            audit["quality_gate"]["status"] = "failed"
            return (
                docx_data,
                f"{candidate_stem}_候選.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                audit,
            )
        if request.format_label == "PDF 文件 (.pdf)":
            audit["pdf_preflight"] = {
                "word_package": audit["package_validation"].get("status"),
                "word_render": audit["qa"].get("status"),
                "word_contract": ir_validation.get("status"),
                "word_quality_gate": audit["qa_levels"].get("status"),
                "eligible": True,
                "message": "Word 核心 QA 通過後才進入 PDF 轉檔",
            }
            data, conversion = self.pdf_converter(docx_data, template["name"])
            name = request.name if requested_suffix == ".pdf" else f"{Path(template['name']).stem}_產出.pdf"
            audit["pdf_conversion"] = conversion
            pdf_preview = render_preview(data, name)
            audit["pdf_qa"] = self._qa(data, name, preview=pdf_preview)
            if audit["pdf_qa"].get("status") != "rendered":
                audit.setdefault("warnings", []).append({
                    "code": "pdf_render_qa_not_completed",
                    "severity": "blocking",
                    "message": "PDF 未完成實際逐頁渲染 QA，已阻斷正式交付",
                    "details": audit["pdf_qa"],
                })
            conversion_lineage = audit_pdf_conversion_lineage(
                source_docx=docx_data,
                pdf_data=data,
                source_audit=audit,
                docx_preview=candidate_preview,
                pdf_preview=pdf_preview,
                conversion=conversion,
            )
            audit["pdf_conversion_lineage"] = conversion_lineage
            pdf_content_audit = audit_pdf_delivery_completeness(
                document,
                extract_text_from_bytes(name, data),
                conversion_lineage,
            )
            audit["pdf_delivery_completeness"] = pdf_content_audit
            if pdf_content_audit["status"] == "pass_by_rendered_lineage":
                audit.setdefault("warnings", []).append({
                    "code": "pdf_text_extraction_order_diagnostic",
                    "severity": "warning",
                    "message": (
                        "PDF 文字抽取器無法連續重建部分窄欄文字；已由完整 DOCX 契約、"
                        "Office 轉檔紀錄、PDF 渲染與全頁像素一致性證明內容未遺失"
                    ),
                    "details": {
                        "extractor": pdf_content_audit.get("extractor_diagnostic"),
                        "lineage_status": conversion_lineage.get("status"),
                        "full_page_parity": conversion_lineage.get("full_page_parity"),
                    },
                })
            elif pdf_content_audit["status"] != "pass":
                audit.setdefault("warnings", []).append({
                    "code": "pdf_content_needs_repair",
                    "severity": "blocking",
                    "message": f"Word 轉 PDF 後有 {pdf_content_audit['missing_units']} 個內容單位需要檢查",
                    "details": pdf_content_audit["missing_preview"],
                })
            if audit["quality_gate"].get("status") != "failed":
                audit["quality_gate"]["status"] = "warning" if audit.get("warnings") else "pass"
            audit["quality_gate"]["hard_checks"]["pdf_render"] = audit["pdf_qa"].get("status")
            audit["quality_gate"]["hard_checks"]["pdf_conversion_lineage"] = conversion_lineage.get("status")
            audit["quality_gate"]["recoverable_checks"]["pdf_content"] = pdf_content_audit["status"]
            audit["qa_categories"]["writing"]["pdf_missing_units"] = pdf_content_audit.get("missing_units", 0)
            audit["qa_categories"]["writing"]["pdf_extractor_diagnostic_missing_units"] = (
                (
                    pdf_content_audit.get("extractor_diagnostic")
                    or pdf_content_audit
                ).get("missing_units", 0)
            )
            audit["qa_categories"]["rendering"] = {
                "status": "warning" if audit["pdf_qa"].get("warnings") else audit["pdf_qa"].get("status"),
                "message": audit["pdf_qa"].get("message", ""),
                "warnings": audit["pdf_qa"].get("warnings", []),
                "conversion_lineage": conversion_lineage.get("status"),
                "full_page_parity": (conversion_lineage.get("full_page_parity") or {}).get("status"),
            }
            audit["qa_levels"] = classify_qa_findings(audit)
            if audit["qa_levels"].get("status") == "blocked":
                # A failed PDF is never exposed under the requested formal PDF
                # name.  Preserve the last structurally valid Word package as
                # an explicitly labelled, non-formal repair candidate instead.
                audit["candidate_only"] = True
                audit["quality_gate"]["status"] = "failed"
                candidate_stem = Path(request.name).stem or Path(template["name"]).stem
                return (
                    docx_data,
                    f"{candidate_stem}_候選.docx",
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    audit,
                )
            return data, name, "application/pdf", audit
        name = request.name if requested_suffix == ".docx" else f"{Path(template['name']).stem}_產出.docx"
        return docx_data, name, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", audit

    def create(self, request: ArtifactRequest) -> dict:
        self._check_cancelled()
        if request.format_label in {"Word 文件 (.docx)", "PDF 文件 (.pdf)"} and self.docx_templates:
            try:
                data, name, mime, audit = self._from_template(request)
                artifact = {"name": name, "data": data, "mime": mime, "template_audit": audit, "qa": audit.get("pdf_qa") or audit.get("qa")}
            except ChatJobCancelled:
                raise
            except Exception as exc:
                # Preserve a useful deliverable when a particular template
                # locator, Office conversion, or fidelity check fails.  The
                # original template remains untouched and the warning makes
                # the degraded format explicit to the user.
                prepared_content = delivery_content(request.content)
                if self.document_strategy == "嚴格版面":
                    name = f"{Path(request.name).stem or 'knowledge_output'}_嚴格套版失敗_候選內容.txt"
                    artifact = {
                        "name": name,
                        "data": prepared_content.encode("utf-8-sig", errors="replace"),
                        "mime": "text/plain",
                        "warnings": [{
                            "code": "strict_template_pipeline_failed",
                            "severity": "blocking",
                            "message": "嚴格版面模式未通過，未改用可能破壞範本的標準版面",
                            "details": str(exc),
                            "candidate_preserved": True,
                        }],
                        "quality_gate": {
                            "status": "failed",
                            "candidate_preserved": True,
                            "degraded_from_template": False,
                        },
                        "qa_categories": {
                            "retrieval": {
                                "status": (self.knowledge_audit or {}).get("status", "not_applicable"),
                                "message": "知識檢索與來源覆蓋",
                            },
                            "generation": {"status": "pass", "message": "已保留生成內容"},
                            "writing": {
                                "status": "failed",
                                "message": "嚴格套版失敗，沒有建立偽裝成正式成果的降級 DOCX/PDF",
                                "error": str(exc),
                            },
                            "rendering": {"status": "not_run", "message": "嚴格套版失敗，未進入渲染"},
                        },
                    }
                    artifact["qa_levels"] = classify_qa_findings(artifact)
                    if self.workspace is not None:
                        try:
                            artifact["saved_to"] = str(save_bytes(
                                self.workspace, f"outputs/{artifact['name']}", artifact["data"]
                            ))
                        except OSError:
                            pass
                    return artifact
                name = f"{Path(request.name).stem or 'knowledge_output'}_套版失敗_候選內容.txt"
                artifact = {
                    "name": name,
                    "data": prepared_content.encode("utf-8-sig", errors="replace"),
                    "mime": "text/plain",
                    "warnings": [{
                        "code": "template_pipeline_failed_closed",
                        "severity": "blocking",
                        "message": "原範本管線未完成；未建立同名或假裝成正式成果的 DOCX/PDF",
                        "details": str(exc),
                        "candidate_preserved": True,
                    }],
                    "quality_gate": {
                        "status": "failed",
                        "candidate_preserved": True,
                        "degraded_from_template": False,
                    },
                    "qa_categories": {
                        "retrieval": {
                            "status": (self.knowledge_audit or {}).get("status", "not_applicable"),
                            "message": "知識檢索與來源覆蓋",
                        },
                        "generation": {"status": "pass", "message": "已保留生成內容"},
                        "writing": {"status": "failed", "message": "範本套版失敗", "error": str(exc)},
                        "rendering": {"status": "not_run", "message": "套版失敗，未進入渲染"},
                    },
                }
                artifact["qa_levels"] = classify_qa_findings(artifact)
        else:
            emit_progress(self.report, "建立交付檔案", 78, f"正在建立 {request.name or request.format_label}")
            prepared_content = delivery_content(request.content)
            structured_suffixes = {".docx", ".pdf", ".pptx", ".xlsx"}
            try:
                data, generated_name, mime = build_artifact(
                    prepared_content,
                    request.format_label,
                    Path(request.name).stem or "knowledge_output",
                )
                expected_suffix = Path(generated_name).suffix.lower()
                requested_path = Path(request.name)
                name = (
                    request.name
                    if requested_path.suffix.lower() == expected_suffix
                    else f"{requested_path.stem or Path(generated_name).stem}{expected_suffix}"
                )
                artifact = {"name": name, "data": data, "mime": mime}
            except ChatJobCancelled:
                raise
            except Exception as exc:
                name = f"{Path(request.name).stem or 'knowledge_output'}_候選內容.txt"
                data = prepared_content.encode("utf-8-sig", errors="replace")
                artifact = {
                    "name": name,
                    "data": data,
                    "mime": "text/plain",
                    "warnings": [{
                        "code": "artifact_builder_fallback_to_text",
                        "severity": "recoverable",
                        "message": "指定格式建立失敗，已保留完整文字候選內容",
                        "details": str(exc),
                        "candidate_preserved": True,
                    }],
                    "quality_gate": {"status": "warning", "candidate_preserved": True},
                }
            suffix = Path(name).suffix.lower()
            if request.capability_constraints:
                artifact["capability_constraints"] = list(request.capability_constraints)
            artifact.setdefault("warnings", []).extend(self._capability_warnings(request))
            document = (
                request.document_ir or parse_document_ir(prepared_content)
                if suffix in structured_suffixes
                else None
            )
            if suffix == ".docx":
                try:
                    artifact["package_validation"] = validate_docx_package(data)
                except Exception as exc:
                    artifact["package_validation"] = {"status": "invalid", "message": str(exc)}
                    artifact.setdefault("warnings", []).append({
                        "code": "invalid_generated_docx_package",
                        "severity": "blocking",
                        "message": "產生的 Word 套件無法安全開啟",
                        "details": str(exc),
                    })
            if suffix in structured_suffixes:
                try:
                    artifact["qa"] = self._qa(data, name)
                except Exception as exc:
                    artifact["qa"] = {
                        "status": "failed",
                        "message": f"渲染 QA 未完成：{exc}",
                        "warnings": [f"render failure: {exc}"],
                    }
                    artifact.setdefault("warnings", []).append({
                        "code": "artifact_render_failed",
                        "severity": "blocking",
                        "message": "正式文件無法完成渲染 QA",
                        "details": str(exc),
                    })
                if suffix in {".docx", ".pdf"} and artifact["qa"].get("status") != "rendered":
                    artifact.setdefault("warnings", []).append({
                        "code": "artifact_render_qa_not_completed",
                        "severity": "blocking",
                        "message": "正式 DOCX/PDF 未完成實際逐頁渲染 QA",
                        "details": artifact["qa"],
                    })
            if suffix in structured_suffixes and document is not None:
                artifact["document_ir_validation"] = validate_document_ir(document)
                if artifact["document_ir_validation"].get("status") == "failed":
                    artifact.setdefault("warnings", []).append({
                        "code": "document_ir_contract_failed",
                        "severity": "blocking",
                        "message": "DocumentIR 仍有缺章、占位內容、缺欄或表格結構錯誤",
                        "details": artifact["document_ir_validation"],
                    })
                unresolved_placeholders = unresolved_document_placeholders(prepared_content)
                if unresolved_placeholders:
                    artifact.setdefault("warnings", []).append({
                        "code": "unresolved_document_placeholders",
                        "severity": "blocking",
                        "message": "正式文件仍包含未填寫的占位內容",
                        "details": unresolved_placeholders[:24],
                        "locations": document_placeholder_locations(prepared_content),
                    })
                try:
                    extracted_output = extract_text_from_bytes(name, data)
                except Exception as exc:
                    extracted_output = ""
                    artifact.setdefault("warnings", []).append({
                        "code": "artifact_round_trip_read_failed",
                        "severity": "blocking",
                        "message": "正式文件無法重新讀取並驗證內容",
                        "details": str(exc),
                    })
                artifact["delivery_completeness"] = audit_document_ir_completeness(
                    document, extracted_output
                )
                if artifact["delivery_completeness"]["status"] != "pass":
                    artifact.setdefault("warnings", []).append({
                        "code": "document_content_needs_repair",
                        "severity": "blocking" if suffix in {".docx", ".pdf"} else "recoverable",
                        "message": (
                            f"{suffix[1:].upper()} 有 "
                            f"{artifact['delivery_completeness']['missing_units']} 個內容單位需要檢查"
                        ),
                        "details": artifact["delivery_completeness"]["missing_preview"],
                    })
                if self.knowledge_audit:
                    artifact["knowledge_coverage"] = self.knowledge_audit
                    finding = knowledge_coverage_finding(self.knowledge_audit)
                    if finding:
                        artifact.setdefault("warnings", []).append(finding)
                artifact["quality_gate"] = {
                    "status": "warning" if artifact.get("warnings") else "pass",
                    "hard_checks": {
                        "package": (artifact.get("package_validation") or {}).get("status", "not_applicable"),
                        "render": artifact["qa"].get("status"),
                    },
                    "recoverable_checks": {
                        "content": artifact["delivery_completeness"]["status"],
                    },
                    "candidate_preserved": True,
                }
                artifact["qa_categories"] = {
                    "retrieval": {
                        "status": (self.knowledge_audit or {}).get("status", "not_applicable"),
                        "message": "知識檢索與來源覆蓋",
                    },
                    "generation": {
                        "status": artifact["document_ir_validation"].get("status", "unknown"),
                        "message": "DocumentIR 結構契約",
                    },
                    "writing": {
                        "status": "pass"
                        if artifact["delivery_completeness"]["status"] == "pass" else "warning",
                        "message": "交付內容完整性",
                        "missing_units": artifact["delivery_completeness"].get("missing_units", 0),
                    },
                    "rendering": {
                        "status": "warning" if artifact["qa"].get("warnings") else artifact["qa"].get("status"),
                        "message": artifact["qa"].get("message", ""),
                        "warnings": artifact["qa"].get("warnings", []),
                    },
                }
            if suffix in {".docx", ".pdf"}:
                levels = classify_qa_findings(artifact)
                if levels.get("status") == "blocked":
                    artifact["candidate_only"] = True
                    artifact["quality_gate"] = {
                        **(artifact.get("quality_gate") or {}),
                        "status": "failed",
                        "candidate_preserved": True,
                    }
                    candidate_stem = Path(request.name).stem or Path(name).stem or "knowledge_output"
                    package_status = str((artifact.get("package_validation") or {}).get("status") or "")
                    if suffix == ".docx" and package_status in {"valid", "validated", "pass"}:
                        artifact["name"] = f"{candidate_stem}_候選.docx"
                    else:
                        artifact["name"] = f"{candidate_stem}_候選內容.txt"
                        artifact["data"] = prepared_content.encode("utf-8-sig", errors="replace")
                        artifact["mime"] = "text/plain"
                    artifact["qa_levels"] = levels
        if "qa_levels" not in artifact and "template_audit" not in artifact:
            artifact["qa_levels"] = classify_qa_findings(artifact)
        if self.workspace is not None:
            try:
                artifact["saved_to"] = str(save_bytes(
                    self.workspace, f"outputs/{artifact['name']}", artifact["data"]
                ))
            except OSError as exc:
                artifact.setdefault("warnings", []).append({
                    "code": "workspace_save_failed",
                    "severity": "recoverable",
                    "message": "工作區保存失敗；下載資料仍保留在目前對話",
                    "details": str(exc),
                    "candidate_preserved": True,
                })
        return artifact
