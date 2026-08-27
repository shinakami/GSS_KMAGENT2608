from src.bdbu_agent.artifact_service import (
    ArtifactRequest,
    ArtifactService,
    audit_delivery_completeness,
    audit_document_ir_completeness,
    audit_visual_fidelity,
    classify_qa_findings,
    delivery_content,
)
from src.bdbu_agent.document_ir import parse_document_ir, template_id
from docx import Document
from io import BytesIO
import pytest
from PIL import Image


def test_delivery_content_removes_internal_knowledge_ids_only():
    content = (
        "庫存需要每日監測 [K9DAD128C87FC]，網路依據保留 [S3]。\n"
        "排程管理 [K4A96BF5BE8FD, K6BE169A347A2]。"
    )

    cleaned = delivery_content(content)

    assert "K9DAD128C87FC" not in cleaned
    assert "K4A96BF5BE8FD" not in cleaned
    assert "K6BE169A347A2" not in cleaned
    assert "庫存需要每日監測" in cleaned
    assert "[S3]" in cleaned


def test_qa_findings_are_separated_into_blocking_recoverable_and_warning_levels():
    levels = classify_qa_findings({
        "package_validation": {"status": "valid"},
        "warnings": [
            {"severity": "recoverable", "message": "can repair"},
            {"severity": "warning", "message": "review"},
        ],
        "qa": {"warnings": ["font substitution"]},
    })
    assert levels["status"] == "repairable"
    assert levels["counts"] == {"blocking": 0, "recoverable": 1, "warnings": 2}
    assert levels["candidate_downloadable"] is True


def test_unresolved_render_markers_block_formal_document_delivery():
    levels = classify_qa_findings({
        "package_validation": {"status": "valid"},
        "qa": {"warnings": ["unresolved Markdown bold markers"]},
    })

    assert levels["status"] == "blocked"
    assert levels["candidate_downloadable"] is False
    assert levels["blocking"][0]["code"] == "render_review_warning"


def test_delivery_completeness_accepts_reformatted_paragraphs_and_table_values():
    generated = """[[SECTION:monitoring]]
## 監控機制
系統每五分鐘執行連線測試。[K9DAD128C87FC]
[[TABLE:alerts]]
|name|threshold|
|---|---|
|CPU 使用率|百分之九十|
[[END_TABLE]]
"""
    extracted = "監控機制\n系統每五分鐘執行連線測試。\nthreshold\tname\n百分之九十\tCPU 使用率"

    audit = audit_delivery_completeness(generated, extracted)

    assert audit["status"] == "pass"
    assert audit["missing_units"] == 0


def test_document_ir_completeness_detects_content_written_to_wrong_section():
    document = parse_document_ir(
        "[[SECTION:first]]\n第一章專屬內容\n[[SECTION:second]]\n第二章專屬內容",
        expected_sections=["first", "second"],
    )
    audit = audit_document_ir_completeness(
        document,
        "第一章專屬內容\n第二章專屬內容",
        position_map={
            "sections": {
                "first": "第二章專屬內容",
                "second": "第一章專屬內容",
            },
            "tables": {},
        },
    )

    assert audit["missing_units"] == 0
    assert audit["misplaced_units"] == 2
    assert audit["position_coverage_ratio"] == 0.0
    assert audit["status"] == "needs_repair"


def test_visual_fidelity_detects_page_chrome_changes():
    reference = Image.new("RGB", (200, 300), "white")
    output = Image.new("RGB", (200, 300), "white")
    for x in range(200):
        for y in range(20):
            output.putpixel((x, y), (0, 0, 0))
    left = BytesIO()
    right = BytesIO()
    reference.save(left, format="PNG")
    output.save(right, format="PNG")

    audit = audit_visual_fidelity(
        {"images": [left.getvalue()]}, {"images": [right.getvalue()]}
    )

    assert audit["status"] == "warning"
    assert audit["page_count_match"] is True
    assert audit["max_chrome_change_ratio"] > 0.03


def test_delivery_completeness_reports_missing_model_content():
    generated = "第一段完整需求。\n第二段不能遺失。"

    audit = audit_delivery_completeness(generated, "第一段完整需求。")

    assert audit["status"] == "failed"
    assert audit["missing_units"] == 1
    assert audit["missing_preview"] == ["第二段不能遺失。"]


def test_delivery_completeness_ignores_word_list_numbers_and_rendered_arrows():
    generated = (
        "1. 監控 $\\rightarrow$ 分析。\n"
        "2. 追蹤處理。\n"
        "* 藥品 $\\xrightarrow{PRODUCED\\_BY}$ 製造廠。"
    )
    extracted = "監控 → 分析。\n追蹤處理。\n藥品 —PRODUCED\\_BY→ 製造廠。"

    audit = audit_delivery_completeness(generated, extracted)

    assert audit["status"] == "pass"


def test_xlsx_and_pptx_use_format_specific_structural_qa():
    service = ArtifactService()

    workbook = service.create(ArtifactRequest(
        name="report.xlsx",
        format_label="Excel 活頁簿 (.xlsx)",
        content="|欄位|內容|\n|---|---|\n|A|B|",
    ))
    presentation = service.create(ArtifactRequest(
        name="report.pptx",
        format_label="PowerPoint 簡報 (.pptx)",
        content="# 標題\n- 第一點\n- 第二點",
    ))

    assert workbook["qa"]["status"] == "validated"
    assert workbook["qa"]["sheets"][0]["nonempty_cells"] == 4
    assert presentation["qa"]["status"] == "validated"
    assert presentation["qa"]["slides"] == 1


def test_template_pipeline_uses_document_ir_and_shared_latex_normalization():
    template = Document()
    template.add_heading("風險警示", level=1)
    template.add_paragraph("舊內容")
    stream = BytesIO()
    template.save(stream)
    data = stream.getvalue()
    identity = template_id(data)
    document = parse_document_ir(
        "[[SECTION:風險警示]]\n風險分數 $\\ge 75$ 時發送通知",
        expected_sections=[{"section_id": "風險警示", "title": "風險警示"}],
        template_identity=identity,
    )
    service = ArtifactService(docx_templates=[{"name": "risk.docx", "data": data, "template_id": identity}])

    artifact = service.create(ArtifactRequest(
        name="risk_output.docx", format_label="Word 文件 (.docx)",
        template_id=identity, document_ir=document, content="",
    ))

    rendered = Document(BytesIO(artifact["data"]))
    assert "≥ 75" in "\n".join(paragraph.text for paragraph in rendered.paragraphs)
    assert artifact["template_audit"]["input_contract"] == "DocumentIR"
    assert artifact["template_audit"]["delivery_completeness"]["status"] == "pass"


def test_template_pipeline_blocks_docx_when_required_table_is_missing(monkeypatch):
    template = Document()
    template.add_heading("需求規格", level=1)
    template.add_paragraph("舊內容")
    table = template.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "需求編號"
    table.cell(0, 1).text = "需求說明"
    stream = BytesIO()
    template.save(stream)
    data = stream.getvalue()
    identity = template_id(data)
    document = parse_document_ir(
        "[[SECTION:需求規格]]\n完整章節文字",
        expected_sections=[{"section_id": "需求規格", "title": "需求規格"}],
        template_identity=identity,
    )
    preview_image = BytesIO()
    Image.new("RGB", (100, 140), "white").save(preview_image, format="PNG")
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.render_preview",
        lambda _data, _name: {
            "status": "rendered", "message": "test", "images": [preview_image.getvalue()],
            "warnings": [], "pdf": b"%PDF-test",
        },
    )
    service = ArtifactService(docx_templates=[{
        "name": "requirements.docx", "data": data, "template_id": identity,
    }])

    artifact = service.create(ArtifactRequest(
        name="requirements_output.docx",
        format_label="Word 文件 (.docx)",
        template_id=identity,
        document_ir=document,
        content="",
    ))

    audit = artifact["template_audit"]
    assert audit["document_ir_validation"]["missing_required_tables"]
    assert audit["qa_levels"]["status"] == "blocked"
    assert audit["qa_levels"]["candidate_downloadable"] is False


def test_multiple_templates_without_permanent_id_fall_back_to_standard_document(monkeypatch):
    templates = []
    for name in ("a.docx", "b.docx"):
        document = Document()
        document.add_heading(name, level=1)
        document.add_paragraph("body")
        stream = BytesIO()
        document.save(stream)
        templates.append({"name": name, "data": stream.getvalue()})
    service = ArtifactService(docx_templates=templates)
    monkeypatch.setattr(service, "_qa", lambda _data, _name: {
        "status": "rendered", "message": "test", "pages": 1, "warnings": [],
    })

    artifact = service.create(ArtifactRequest(
        name="unrelated.docx", format_label="Word 文件 (.docx)",
        content="[[SECTION:a.docx]]\n內容",
    ))

    assert artifact["data"]
    assert artifact["name"].endswith(".docx")
    assert artifact["warnings"][0]["code"] == "template_pipeline_degraded"


def test_strict_layout_never_silently_falls_back_to_generic_docx():
    templates = []
    for name in ("a.docx", "b.docx"):
        document = Document()
        document.add_heading(name, level=1)
        document.add_paragraph("body")
        stream = BytesIO()
        document.save(stream)
        templates.append({"name": name, "data": stream.getvalue()})
    service = ArtifactService(docx_templates=templates, document_strategy="嚴格版面")

    artifact = service.create(ArtifactRequest(
        name="unrelated.docx", format_label="Word 文件 (.docx)",
        content="[[SECTION:a.docx]]\n內容",
    ))

    assert artifact["name"].endswith("_嚴格套版失敗_候選內容.txt")
    assert artifact["warnings"][0]["code"] == "strict_template_pipeline_failed"
    assert artifact["quality_gate"]["status"] == "failed"


def test_render_qa_failure_is_a_warning_and_keeps_candidate(monkeypatch):
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.render_preview",
        lambda _data, _name: {
            "status": "qa_failed", "message": "excess blank pages",
            "images": [b"png"], "warnings": [],
        },
    )

    qa = ArtifactService._qa(b"candidate", "candidate.docx")

    assert qa["status"] == "warning"
    assert qa["render_status"] == "qa_failed"
    assert "excess blank pages" in qa["warnings"][0]


def test_basic_artifact_failure_falls_back_to_downloadable_text(monkeypatch):
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.build_artifact",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("binary writer unavailable")),
    )

    artifact = ArtifactService().create(ArtifactRequest(
        name="report.pdf", format_label="PDF 文件 (.pdf)", content="完整候選內容",
    ))

    assert artifact["name"].endswith("_候選內容.txt")
    assert "完整候選內容" in artifact["data"].decode("utf-8-sig")
    assert artifact["warnings"][0]["code"] == "artifact_builder_fallback_to_text"


def test_generic_pdf_uses_document_ir_normalization_for_latex_completeness():
    service = ArtifactService()
    artifact = service.create(ArtifactRequest(
        name="risk.pdf",
        format_label="PDF 文件 (.pdf)",
        content="- **第一層 (介面)：** 觸發條件：風險分數 $\\ge 75$ 或許可證 90 天內到期。",
    ))

    assert artifact["delivery_completeness"]["status"] == "pass"
    assert artifact["quality_gate"]["status"] == "pass"


def test_generic_structured_output_preserves_candidate_on_recoverable_content_mismatch(monkeypatch):
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.extract_text_from_bytes",
        lambda _name, _data: "",
    )
    service = ArtifactService()
    artifact = service.create(ArtifactRequest(
        name="candidate.pdf",
        format_label="PDF 文件 (.pdf)",
        content="這是必須保留的完整內容。",
    ))

    assert artifact["data"]
    assert artifact["delivery_completeness"]["status"] == "needs_repair"
    assert artifact["quality_gate"]["status"] == "warning"
    assert artifact["quality_gate"]["candidate_preserved"] is True
