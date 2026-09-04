from src.bdbu_agent.artifact_service import (
    ArtifactRequest,
    ArtifactService,
    audit_delivery_completeness,
    audit_document_ir_round_trip,
    audit_document_ir_completeness,
    audit_document_ir_cell_round_trip,
    audit_full_page_render_parity,
    audit_pdf_conversion_lineage,
    audit_pdf_delivery_completeness,
    audit_visual_fidelity,
    classify_qa_findings,
    delivery_content,
    knowledge_coverage_finding,
)
from src.bdbu_agent.document_ir import (
    DocumentBlock,
    DocumentIR,
    DocumentSection,
    parse_document_ir,
    template_id,
    validate_document_ir,
)
from src.bdbu_agent.document_loader import extract_text_from_bytes
from src.bdbu_agent.office_toolchain import (
    convert_docx_to_pdf,
    extract_docx_position_map,
    extract_docx_template_schema,
    render_preview,
    validate_docx_package,
)
from docx import Document
from io import BytesIO
from pathlib import Path
import pytest
from PIL import Image


def _solid_png(color: str, size: tuple[int, int] = (100, 140)) -> bytes:
    stream = BytesIO()
    Image.new("RGB", size, color).save(stream, format="PNG")
    return stream.getvalue()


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


def test_knowledge_coverage_classification_keeps_noncritical_gaps_reviewable():
    review = knowledge_coverage_finding({
        "status": "needs_review",
        "available_chunks": 8,
        "claim_units": 4,
        "supported_claims": 0,
        "inferred_support_claims": 4,
        "invalid_citations": 0,
        "missing_sections": [],
        "details": [],
    })
    blocked = knowledge_coverage_finding({
        "status": "needs_review",
        "available_chunks": 8,
        "claim_units": 4,
        "supported_claims": 3,
        "inferred_support_claims": 0,
        "invalid_citations": 0,
        "missing_sections": ["security"],
        "details": [],
    })

    assert review["severity"] == "recoverable"
    assert blocked["severity"] == "recoverable"


def test_knowledge_coverage_strict_mode_can_still_block(monkeypatch):
    monkeypatch.setenv("BDBU_KNOWLEDGE_QA_STRICT", "1")
    finding = knowledge_coverage_finding({
        "status": "needs_review", "available_chunks": 8, "claim_units": 4,
        "supported_claims": 3, "inferred_support_claims": 0,
        "invalid_citations": 0, "missing_sections": ["security"], "details": [],
    })

    assert finding["severity"] == "blocking"


def test_generic_pdf_does_not_block_only_for_noncritical_knowledge_gaps(monkeypatch):
    monkeypatch.setattr(
        ArtifactService,
        "_qa",
        staticmethod(lambda _data, _name, **_kwargs: {
            "status": "rendered", "message": "test", "pages": 1, "warnings": []
        }),
    )
    service = ArtifactService(knowledge_audit={
        "status": "needs_review",
        "available_chunks": 5,
        "claim_units": 2,
        "supported_claims": 1,
        "inferred_support_claims": 0,
        "invalid_citations": 0,
        "missing_sections": ["security"],
        "details": [],
    })

    artifact = service.create(ArtifactRequest(
        name="knowledge.pdf",
        format_label="PDF 文件 (.pdf)",
        content="# 報告\n完整內容",
    ))

    assert artifact["qa_levels"]["status"] == "repairable"
    assert artifact.get("candidate_only") is not True
    assert artifact["name"].endswith(".pdf")
    assert artifact["knowledge_coverage"]["missing_sections"] == ["security"]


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


def test_pdf_to_word_same_layout_constraint_blocks_formal_claim_but_preserves_valid_candidate(monkeypatch):
    service = ArtifactService()
    monkeypatch.setattr(
        service,
        "_qa",
        lambda *_args, **_kwargs: {
            "status": "rendered", "message": "all pages rendered", "warnings": [], "images": [],
        },
    )

    artifact = service.create(ArtifactRequest(
        name="converted.docx",
        format_label="Word 文件 (.docx)",
        content="重建後的內容",
        capability_constraints=[{
            "source_name": "source.pdf",
            "source_format": "pdf",
            "target_format": "docx",
            "capability": "content_rebuild_only",
            "preserve_layout_requested": True,
        }],
    ))

    assert artifact["candidate_only"] is True
    assert artifact["name"] == "converted_候選.docx"
    assert artifact["mime"].endswith("wordprocessingml.document")
    assert artifact["data"].startswith(b"PK")
    assert artifact["qa_levels"]["status"] == "blocked"
    assert any(item["code"] == "pdf_content_rebuild_only" for item in artifact["warnings"])


def test_requested_filename_suffix_is_corrected_to_actual_artifact_format(monkeypatch):
    service = ArtifactService()
    monkeypatch.setattr(
        service,
        "_qa",
        lambda *_args, **_kwargs: {
            "status": "rendered", "message": "all pages rendered", "warnings": [], "images": [],
        },
    )

    artifact = service.create(ArtifactRequest(
        name="not-a-pdf.pdf",
        format_label="Word 文件 (.docx)",
        content="這是 Word 內容",
    ))

    assert artifact["name"].endswith(".docx")
    assert artifact["data"].startswith(b"PK")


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


def test_document_ir_completeness_accepts_verified_position_when_generic_loader_omits_unit():
    document = parse_document_ir(
        "[[SECTION:verified]]\n僅能由 OOXML 定位讀回的完整內容",
        expected_sections=["verified"],
    )

    audit = audit_document_ir_completeness(
        document,
        "",
        position_map={
            "sections": {"verified": "僅能由 OOXML 定位讀回的完整內容"},
            "tables": {},
        },
    )

    assert audit["status"] == "pass"
    assert audit["missing_units"] == 0
    assert audit["generic_extraction_missing_units"] == 1
    assert audit["position_matched_units"] == 1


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


def test_pdf_conversion_lineage_requires_full_page_pixel_parity():
    document = parse_document_ir(
        "[[SECTION:verified]]\n窄欄內必須完整保留的 BDBU11-01-01",
        expected_sections=["verified"],
    )
    source_audit = {
        "package_validation": {"status": "valid"},
        "document_ir_validation": {"status": "pass"},
        "delivery_completeness": {"status": "pass"},
        "round_trip": {"status": "pass"},
        "cell_round_trip": {"status": "not_applicable"},
    }
    source_preview = {"status": "rendered", "images": [_solid_png("white")]}
    matching_preview = {"status": "rendered", "images": [_solid_png("white")]}
    changed_preview = {"status": "rendered", "images": [_solid_png("black")]}
    conversion = {
        "engine": "microsoft_word",
        "attempts": [{"engine": "microsoft_word", "returncode": 0}],
    }

    passed = audit_pdf_conversion_lineage(
        source_docx=b"verified-docx",
        pdf_data=b"%PDF-1.7\nverified",
        source_audit=source_audit,
        docx_preview=source_preview,
        pdf_preview=matching_preview,
        conversion=conversion,
    )
    failed = audit_pdf_conversion_lineage(
        source_docx=b"verified-docx",
        pdf_data=b"%PDF-1.7\nchanged",
        source_audit=source_audit,
        docx_preview=source_preview,
        pdf_preview=changed_preview,
        conversion=conversion,
    )

    resolved = audit_pdf_delivery_completeness(document, "", passed)
    rejected = audit_pdf_delivery_completeness(document, "", failed)
    assert passed["status"] == "pass"
    assert passed["full_page_parity"]["status"] == "pass"
    assert resolved["status"] == "pass_by_rendered_lineage"
    assert resolved["missing_units"] == 0
    assert resolved["extractor_diagnostic"]["missing_units"] == 1
    assert failed["status"] == "failed"
    assert failed["failed_checks"] == ["full_page_pixel_parity"]
    assert rejected["status"] == "needs_repair"


def test_pdf_conversion_lineage_accepts_structurally_valid_ir_with_knowledge_warning():
    document = parse_document_ir(
        "[[SECTION:verified]]\n有來源待複核但已完整寫入的內容",
        expected_sections=["verified"],
    )
    document.warnings.append({
        "code": "knowledge_grounding_needs_review",
        "severity": "warning",
    })
    source_audit = {
        "package_validation": {"status": "valid"},
        "document_ir_validation": validate_document_ir(
            document, expected_sections=["verified"]
        ),
        "delivery_completeness": {"status": "pass"},
        "round_trip": {"status": "pass"},
        "cell_round_trip": {"status": "not_applicable"},
    }
    preview = {"status": "rendered", "images": [_solid_png("white")]}
    lineage = audit_pdf_conversion_lineage(
        source_docx=b"verified-docx",
        pdf_data=b"%PDF-1.7\nverified",
        source_audit=source_audit,
        docx_preview=preview,
        pdf_preview=preview,
        conversion={
            "engine": "microsoft_word",
            "attempts": [{"engine": "microsoft_word", "returncode": 0}],
        },
    )

    resolved = audit_pdf_delivery_completeness(document, "", lineage)

    assert source_audit["document_ir_validation"]["status"] == "warning"
    assert lineage["status"] == "pass"
    assert resolved["status"] == "pass_by_rendered_lineage"
    assert resolved["extractor_diagnostic"]["missing_units"] == 1


@pytest.mark.parametrize(
    ("pdf_matches", "expected_suffix", "expected_status"),
    [(True, ".pdf", "pass_by_rendered_lineage"), (False, "_候選.docx", "needs_repair")],
)
def test_template_pdf_lineage_downgrades_only_verified_extractor_gaps(
    monkeypatch, pdf_matches, expected_suffix, expected_status,
):
    template = Document()
    template.add_heading("驗證章節", level=1)
    template.add_paragraph("原始內容")
    stream = BytesIO()
    template.save(stream)
    data = stream.getvalue()
    identity = template_id(data)
    document = parse_document_ir(
        "[[SECTION:驗證章節]]\n窄欄換行後仍存在的 BDBU11-01-01",
        expected_sections=[{"section_id": "驗證章節", "title": "驗證章節"}],
        template_identity=identity,
    )
    white = _solid_png("white")
    black = _solid_png("black")

    def fake_preview(_data, name):
        image = (white if pdf_matches else black) if str(name).endswith(".pdf") else white
        return {
            "status": "rendered", "message": "rendered", "images": [image],
            "warnings": [], "engine": "microsoft_word",
        }

    monkeypatch.setattr("src.bdbu_agent.artifact_service.render_preview", fake_preview)
    monkeypatch.setattr("src.bdbu_agent.artifact_service.extract_text_from_bytes", lambda *_args: "")
    service = ArtifactService(
        docx_templates=[{"name": "verified.docx", "data": data, "template_id": identity}],
        pdf_converter=lambda *_args: (
            b"%PDF-1.7\nverified",
            {
                "engine": "microsoft_word",
                "attempts": [{"engine": "microsoft_word", "returncode": 0}],
            },
        ),
    )

    artifact = service.create(ArtifactRequest(
        name="verified.pdf",
        format_label="PDF 文件 (.pdf)",
        content="",
        template_id=identity,
        document_ir=document,
    ))
    audit = artifact["template_audit"]

    assert artifact["name"].endswith(expected_suffix)
    assert audit["pdf_delivery_completeness"]["status"] == expected_status
    if pdf_matches:
        assert artifact["mime"] == "application/pdf"
        assert audit["qa_levels"]["status"] in {"warning", "repairable"}
        assert not audit["qa_levels"]["blocking"]
        assert audit["qa_categories"]["writing"]["pdf_missing_units"] == 0
        assert audit["qa_categories"]["writing"]["pdf_extractor_diagnostic_missing_units"] > 0
        assert any(item["code"] == "pdf_text_extraction_order_diagnostic" for item in audit["warnings"])
    else:
        assert artifact["mime"].endswith("wordprocessingml.document")
        assert audit["qa_levels"]["status"] == "blocked"
        assert audit["qa_categories"]["writing"]["pdf_extractor_diagnostic_missing_units"] > 0
        assert any(item["code"] == "pdf_content_needs_repair" for item in audit["warnings"])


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


@pytest.mark.office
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


@pytest.mark.office
@pytest.mark.integration
def test_real_cp4111f03_full_contract_round_trip_when_fixture_is_available(cp4111_template_path):
    path = cp4111_template_path
    data = path.read_bytes()
    schema = extract_docx_template_schema(data)
    identity = template_id(data)
    tables_by_section: dict[str, list[dict]] = {}
    for contract in schema["tables"]:
        if contract.get("required"):
            tables_by_section.setdefault(contract["section_id"], []).append(contract)

    sections: list[DocumentSection] = []
    for section_index, contract in enumerate(schema["sections"], 1):
        section_id = contract["section_id"]
        blocks = [DocumentBlock(
            type="paragraph",
            text=f"完整契約章節 {section_index}：{contract['title']} 的唯一驗證內容。",
        )]
        for table_index, table in enumerate(tables_by_section.get(section_id, []), 1):
            headers = [field["field_id"] for field in table["fields"]]
            blocks.append(DocumentBlock(
                type="table",
                table_id=table["table_id"],
                headers=headers,
                metadata={"contracted": True},
                rows=[[
                    f"S{section_index}-T{table_index}-F{field_index}-{header}"
                    for field_index, header in enumerate(headers, 1)
                ]],
            ))
        sections.append(DocumentSection(
            section_id=section_id,
            title=contract["title"],
            blocks=blocks,
        ))
    document = DocumentIR(sections=sections, template_id=identity)
    service = ArtifactService(docx_templates=[{
        "name": path.name, "data": data, "template_id": identity,
    }])

    artifact = service.create(ArtifactRequest(
        name="CP4111F03_full_contract.docx",
        format_label="Word 文件 (.docx)",
        content="",
        template_id=identity,
        document_ir=document,
    ))
    audit = artifact["template_audit"]

    assert len(schema["sections"]) == 18
    assert sum(bool(item.get("required")) for item in schema["tables"]) == 7
    assert audit["document_ir_validation"]["status"] == "pass"
    assert audit["package_validation"]["status"] == "valid"
    assert audit["qa"]["status"] == "rendered"
    assert audit["qa"]["pages"] == 16
    assert audit["delivery_completeness"]["status"] == "pass"
    assert audit["delivery_completeness"]["missing_units"] == 0
    assert audit["round_trip"]["status"] == "pass"
    assert audit["cell_round_trip"]["status"] == "pass"
    assert audit["cell_round_trip"]["missing_cells"] == 0


@pytest.mark.office
@pytest.mark.integration
def test_verified_cp4111f03_pdf_uses_rendered_lineage_when_text_order_is_non_contiguous(
    cp4111_template_path, cp4111_verified_output_path,
):
    template_path = cp4111_template_path
    verified_path = cp4111_verified_output_path
    template_data = template_path.read_bytes()
    verified_data = verified_path.read_bytes()
    schema = extract_docx_template_schema(template_data)
    identity = template_id(template_data)
    required_by_section: dict[str, list[dict]] = {}
    for contract in schema["tables"]:
        if contract.get("required"):
            required_by_section.setdefault(contract["section_id"], []).append(contract)

    sections: list[DocumentSection] = []
    for section_index, contract in enumerate(schema["sections"], 1):
        blocks = [DocumentBlock(
            type="paragraph",
            text=f"BDBU完整寫入驗證內容{section_index:02d}",
        )]
        for table in required_by_section.get(contract["section_id"], []):
            headers = [field["field_id"] for field in table["fields"]]
            blocks.append(DocumentBlock(
                type="table",
                table_id=table["table_id"],
                headers=headers,
                metadata={"contracted": True},
                rows=[[
                    f"BDBU{section_index:02d}-01-{field_index:02d}"
                    for field_index in range(1, len(headers) + 1)
                ]],
            ))
        sections.append(DocumentSection(
            section_id=contract["section_id"], title=contract["title"], blocks=blocks,
        ))
    document = DocumentIR(sections=sections, template_id=identity)
    positions = extract_docx_position_map(verified_data, template_schema=schema)
    source_audit = {
        "package_validation": validate_docx_package(verified_data),
        "document_ir_validation": validate_document_ir(
            document,
            expected_section_ids=[item["section_id"] for item in schema["sections"]],
            required_table_ids=[item["table_id"] for item in schema["tables"] if item.get("required")],
            expected_sections=schema["sections"],
            allowed_tables=schema["tables"],
        ),
        "delivery_completeness": audit_document_ir_completeness(
            document,
            extract_text_from_bytes(verified_path.name, verified_data),
            position_map=positions,
        ),
        "round_trip": audit_document_ir_round_trip(document, positions),
        "cell_round_trip": audit_document_ir_cell_round_trip(document, positions),
    }
    docx_preview = render_preview(verified_data, verified_path.name)
    pdf_data, conversion = convert_docx_to_pdf(verified_data, verified_path.name)
    pdf_preview = render_preview(pdf_data, "CP4111F03_BDBU_roundtrip_verified.pdf")
    lineage = audit_pdf_conversion_lineage(
        source_docx=verified_data,
        pdf_data=pdf_data,
        source_audit=source_audit,
        docx_preview=docx_preview,
        pdf_preview=pdf_preview,
        conversion=conversion,
    )
    extracted = extract_text_from_bytes("CP4111F03_BDBU_roundtrip_verified.pdf", pdf_data)
    raw_pdf_audit = audit_document_ir_completeness(document, extracted)
    resolved = audit_pdf_delivery_completeness(document, extracted, lineage)

    assert source_audit["delivery_completeness"]["required_units"] == 50
    assert source_audit["delivery_completeness"]["status"] == "pass"
    assert source_audit["round_trip"]["status"] == "pass"
    assert source_audit["cell_round_trip"]["status"] == "pass"
    assert source_audit["cell_round_trip"]["expected_cells"] == 32
    assert docx_preview["status"] == "rendered"
    assert pdf_preview["status"] == "rendered"
    assert len(docx_preview["images"]) == len(pdf_preview["images"]) == 16
    assert raw_pdf_audit["required_units"] == 50
    assert raw_pdf_audit["matched_units"] < 50
    assert lineage["status"] == "pass"
    assert lineage["conversion_engine"] in {"microsoft_word", "libreoffice"}
    assert lineage["full_page_parity"]["status"] == "pass"
    assert lineage["full_page_parity"]["max_page_change_ratio"] <= 0.002
    assert resolved["status"] == "pass_by_rendered_lineage"
    assert resolved["matched_units"] == 50
    assert resolved["missing_units"] == 0
    assert resolved["extractor_diagnostic"]["missing_units"] > 0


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
    assert artifact["name"].endswith("_候選內容.txt")
    assert artifact["quality_gate"]["status"] == "failed"
    assert artifact["warnings"][0]["code"] == "template_pipeline_failed_closed"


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
    assert artifact["quality_gate"]["status"] == "failed"
    assert artifact["quality_gate"]["candidate_preserved"] is True
    assert artifact["candidate_only"] is True
    assert artifact["name"].endswith("_候選內容.txt")


def test_cell_round_trip_rejects_values_written_into_the_wrong_columns():
    document = parse_document_ir(
        "[[SECTION:data]]\n[[TABLE:people]]\n"
        "|name|description|\n|---|---|\n|Alice|Owner|\n[[END_TABLE]]",
        expected_sections=[{"section_id": "data", "title": "Data"}],
        allowed_tables=[{
            "table_id": "people", "section_id": "data", "layout": "records",
            "fields": [
                {"field_id": "name", "title": "name", "column": 0},
                {"field_id": "description", "title": "description", "column": 1},
            ],
        }],
    )
    audit = audit_document_ir_cell_round_trip(document, {
        "table_cells": {
            "people": [
                {"record_index": 0, "column": 0, "field_id": "name", "text": "Owner"},
                {"record_index": 0, "column": 1, "field_id": "description", "text": "Alice"},
            ]
        }
    })

    assert audit["status"] == "needs_repair"
    assert audit["missing_cells"] == 2


def test_generic_formal_docx_with_placeholder_is_only_a_blocked_candidate(monkeypatch):
    service = ArtifactService()
    monkeypatch.setattr(service, "_qa", lambda _data, _name: {
        "status": "rendered", "message": "test", "pages": 1, "warnings": [],
    })

    artifact = service.create(ArtifactRequest(
        name="formal.docx",
        format_label="Word 文件 (.docx)",
        content="# 規格\n【待補：必要內容】",
    ))

    assert any(
        item["code"] == "unresolved_document_placeholders"
        for item in artifact["warnings"]
    )
    assert artifact["quality_gate"]["status"] == "failed"
    assert artifact["candidate_only"] is True
    assert artifact["name"] == "formal_候選.docx"


def test_pdf_converter_is_never_called_before_word_gate_passes(monkeypatch):
    template = Document()
    template.add_heading("Overview", level=1)
    template.add_paragraph("old")
    stream = BytesIO()
    template.save(stream)
    data = stream.getvalue()
    identity = template_id(data)
    document = parse_document_ir(
        "[[SECTION:overview]]\nnew content",
        expected_sections=[{"section_id": "overview", "title": "Overview"}],
        template_identity=identity,
    )
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.render_preview",
        lambda *_args, **_kwargs: {
            "status": "rendered", "message": "rendered", "images": [], "warnings": [],
        },
    )

    service = ArtifactService(
        docx_templates=[{"name": "template.docx", "data": data, "template_id": identity}],
        knowledge_audit={
            "status": "failed", "available_chunks": 0, "claim_units": 1,
            "supported_claims": 0, "inferred_support_claims": 0,
            "missing_sections": ["overview"], "details": [],
        },
        pdf_converter=lambda *_args: (_ for _ in ()).throw(
            AssertionError("PDF conversion must not run")
        ),
    )

    artifact = service.create(ArtifactRequest(
        name="output.pdf", format_label="PDF 文件 (.pdf)", content="",
        template_id=identity, document_ir=document,
    ))

    assert artifact["name"].endswith("_候選.docx")
    assert artifact["template_audit"]["qa_levels"]["status"] == "blocked"
    assert "pdf_conversion" not in artifact["template_audit"]
