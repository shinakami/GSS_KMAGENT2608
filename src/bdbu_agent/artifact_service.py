"""Single deterministic artifact creation and QA service."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable
import re

from openpyxl import load_workbook
from pptx import Presentation

from .artifact_builder import build_artifact
from .chat_jobs import ChatJobCancelled, emit_progress
from .document_loader import extract_text_from_bytes
from .document_ir import (
    DocumentIR,
    canonical_document_text,
    document_ir_to_writer_text,
    document_ir_units,
    parse_document_ir,
    template_id as calculate_template_id,
    validate_document_ir,
)
from .office_toolchain import (
    apply_document_ir_to_docx,
    audit_document_navigation,
    audit_docx_template_fidelity,
    convert_docx_to_pdf,
    extract_docx_template_schema,
    insert_document_assets,
    render_preview,
    validate_docx_package,
)
from .workspace_tools import save_bytes


_KNOWLEDGE_CITATION_RE = re.compile(
    r"\s*\[K[0-9A-F]{12}(?:\s*[,，;；]\s*K[0-9A-F]{12})*\]",
    re.IGNORECASE,
)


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


def audit_document_ir_completeness(document: DocumentIR, extracted_output: str) -> dict:
    required = document_ir_units(document)
    output = canonical_document_text(extracted_output)
    missing = [unit for unit in required if unit["canonical"] not in output]
    return {
        "status": "pass" if not missing else "needs_repair",
        "severity": "none" if not missing else "recoverable",
        "required_units": len(required),
        "matched_units": len(required) - len(missing),
        "missing_units": len(missing),
        "coverage_ratio": round((len(required) - len(missing)) / max(1, len(required)), 4),
        "missing_preview": [item["text"] for item in missing[:12]],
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
    def _qa(data: bytes, name: str) -> dict:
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
                raise ValueError(f"XLSX 結構 QA 失敗：{exc}") from exc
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
                raise ValueError(f"PPTX 結構 QA 失敗：{exc}") from exc
        preview = render_preview(data, name)
        qa = {
            "status": preview.get("status"),
            "message": preview.get("message"),
            "pages": len(preview.get("images", [])),
            "warnings": preview.get("warnings", []),
        }
        if preview.get("status") != "rendered":
            raise ValueError(f"Artifact render QA failed: {preview.get('message', 'unknown error')}")
        return qa

    def _from_template(self, request: ArtifactRequest) -> tuple[bytes, str, str, dict]:
        template = self._select_template(request)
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
        ir_validation = validate_document_ir(document)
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
        audit["table_contract_normalization"] = {
            "converted_count": sum(
                1 for item in document.warnings if item.get("code") in {"uncontracted_table", "inline_table"}
            ),
            "warnings": list(document.warnings),
        }
        audit["document_assets"] = asset_audit
        audit["navigation"] = audit_document_navigation(docx_data)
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
            raise ValueError(
                f"文件內容完整性檢查失敗：仍有 {audit['omitted_targeted_blocks']} 個定位內容區塊未寫入"
                + (("；" + "；".join(details)) if details else "")
            )
        audit["package_validation"] = validate_docx_package(docx_data)
        audit["template_fidelity"] = audit_docx_template_fidelity(
            template["data"],
            docx_data,
            allow_structural_growth=self.document_strategy == "完整內容優先",
        )
        if self.knowledge_audit:
            audit["knowledge_coverage"] = self.knowledge_audit

        reference = render_preview(template["data"], template["name"])
        audit["qa"] = self._qa(docx_data, template["name"])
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
        if audit.get("changed_nodes", 0) == 0:
            raise ValueError(f"範本 {template['name']} 沒有成功寫入任何內容")

        content_audit = audit_document_ir_completeness(
            document, extract_text_from_bytes("output.docx", docx_data)
        )
        audit["delivery_completeness"] = content_audit
        if content_audit["status"] != "pass":
            audit.setdefault("warnings", []).append({
                "code": "document_content_needs_repair",
                "severity": "recoverable",
                "message": f"有 {content_audit['missing_units']} 個內容單位需要檢查",
                "details": content_audit["missing_preview"],
            })
        audit["quality_gate"] = {
            "status": "warning" if audit.get("warnings") else "pass",
            "hard_checks": {
                "package": audit["package_validation"].get("status", "validated"),
                "template_fidelity": audit["template_fidelity"].get("status"),
                "render": audit["qa"].get("status"),
            },
            "recoverable_checks": {"content": content_audit["status"]},
            "candidate_preserved": True,
        }

        requested_suffix = Path(request.name).suffix.lower()
        if request.format_label == "PDF 文件 (.pdf)":
            data, conversion = self.pdf_converter(docx_data, template["name"])
            name = request.name if requested_suffix == ".pdf" else f"{Path(template['name']).stem}_產出.pdf"
            audit["pdf_conversion"] = conversion
            audit["pdf_qa"] = self._qa(data, name)
            pdf_content_audit = audit_document_ir_completeness(
                document, extract_text_from_bytes(name, data)
            )
            audit["pdf_delivery_completeness"] = pdf_content_audit
            if pdf_content_audit["status"] != "pass":
                audit.setdefault("warnings", []).append({
                    "code": "pdf_content_needs_repair",
                    "severity": "recoverable",
                    "message": f"Word 轉 PDF 後有 {pdf_content_audit['missing_units']} 個內容單位需要檢查",
                    "details": pdf_content_audit["missing_preview"],
                })
            audit["quality_gate"]["status"] = "warning" if audit.get("warnings") else "pass"
            audit["quality_gate"]["hard_checks"]["pdf_render"] = audit["pdf_qa"].get("status")
            audit["quality_gate"]["recoverable_checks"]["pdf_content"] = pdf_content_audit["status"]
            return data, name, "application/pdf", audit
        name = request.name if requested_suffix == ".docx" else f"{Path(template['name']).stem}_產出.docx"
        return docx_data, name, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", audit

    def create(self, request: ArtifactRequest) -> dict:
        self._check_cancelled()
        if request.format_label in {"Word 文件 (.docx)", "PDF 文件 (.pdf)"} and self.docx_templates:
            data, name, mime, audit = self._from_template(request)
            artifact = {"name": name, "data": data, "mime": mime, "template_audit": audit, "qa": audit.get("pdf_qa") or audit.get("qa")}
        else:
            emit_progress(self.report, "建立交付檔案", 78, f"正在建立 {request.name or request.format_label}")
            prepared_content = delivery_content(request.content)
            structured_suffixes = {".docx", ".pdf", ".pptx", ".xlsx"}
            data, generated_name, mime = build_artifact(
                prepared_content,
                request.format_label,
                Path(request.name).stem or "knowledge_output",
            )
            name = request.name if Path(request.name).suffix else generated_name
            artifact = {"name": name, "data": data, "mime": mime}
            suffix = Path(name).suffix.lower()
            document = (
                request.document_ir or parse_document_ir(prepared_content)
                if suffix in structured_suffixes
                else None
            )
            if suffix == ".docx":
                artifact["package_validation"] = validate_docx_package(data)
            if suffix in structured_suffixes:
                artifact["qa"] = self._qa(data, name)
            if suffix in structured_suffixes and document is not None:
                artifact["document_ir_validation"] = validate_document_ir(document)
                artifact["delivery_completeness"] = audit_document_ir_completeness(
                    document, extract_text_from_bytes(name, data)
                )
                if artifact["delivery_completeness"]["status"] != "pass":
                    artifact.setdefault("warnings", []).append({
                        "code": "document_content_needs_repair",
                        "severity": "recoverable",
                        "message": (
                            f"{suffix[1:].upper()} 有 "
                            f"{artifact['delivery_completeness']['missing_units']} 個內容單位需要檢查"
                        ),
                        "details": artifact["delivery_completeness"]["missing_preview"],
                    })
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
        if self.workspace is not None:
            artifact["saved_to"] = str(save_bytes(self.workspace, f"outputs/{artifact['name']}", artifact["data"]))
        return artifact
