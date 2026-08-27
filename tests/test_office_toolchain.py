from io import BytesIO
from copy import copy
from zipfile import ZipFile

import pytest
from docx import Document
from docx.shared import RGBColor, Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from openpyxl import Workbook, load_workbook
from pypdf import PdfReader

from src.bdbu_agent.office_toolchain import (
    apply_generated_content_to_docx,
    apply_template,
    audit_docx_template_fidelity,
    audit_docx_fonts,
    audit_docx_layout,
    audit_docx_permanent_anchors,
    convert_docx_to_pdf,
    extract_docx_section_map,
    extract_docx_template_schema,
    insert_document_assets,
    audit_document_navigation,
    extract_template_text,
    render_preview,
    preflight_docx_template,
    validate_docx_package,
)


def test_docx_preflight_rejects_invalid_package_before_generation():
    audit = preflight_docx_template(b"not-a-docx", "broken.docx")
    assert audit["status"] == "invalid"
    assert audit["compatible"] is False
    assert audit["hard_errors"]


def test_docx_preflight_compiles_sections_and_tables():
    document = Document()
    document.add_heading("功能規格", level=1)
    document.add_table(rows=2, cols=2)
    source = BytesIO()
    document.save(source)
    audit = preflight_docx_template(source.getvalue(), "template.docx")
    assert audit["compatible"] is True
    assert audit["sections"] == 1
    assert audit["tables"] == 1


def test_docx_replacement_preserves_package_and_cross_run_text():
    document = Document()
    paragraph = document.add_paragraph()
    paragraph.add_run("{{PRO").bold = True
    paragraph.add_run("JECT}}")
    source = BytesIO()
    document.save(source)

    output, audit = apply_template(source.getvalue(), "template.docx", {"{{PROJECT}}": "BDBU"})
    result = Document(BytesIO(output))
    assert result.paragraphs[0].text == "BDBU"
    assert result.paragraphs[0].runs[0].bold is True
    assert audit["changed_nodes"] >= 1
    with ZipFile(BytesIO(source.getvalue())) as before, ZipFile(BytesIO(output)) as after:
        assert before.read("word/styles.xml") == after.read("word/styles.xml")


def test_docx_replacement_does_not_join_separate_paragraphs():
    document = Document()
    document.add_paragraph("{{PRO")
    document.add_paragraph("JECT}}")
    source = BytesIO()
    document.save(source)

    output, audit = apply_template(source.getvalue(), "template.docx", {"{{PROJECT}}": "BDBU"})
    result = Document(BytesIO(output))

    assert [paragraph.text for paragraph in result.paragraphs] == ["{{PRO", "JECT}}"]
    assert audit["changed_nodes"] == 0


def test_xlsx_replacement_preserves_formula_and_format():
    workbook = Workbook()
    sheet = workbook.active
    sheet["A1"] = "{{TITLE}}"
    bold_font = copy(sheet["A1"].font)
    bold_font.bold = True
    sheet["A1"].font = bold_font
    sheet["B1"] = "=1+1"
    source = BytesIO()
    workbook.save(source)

    output, _ = apply_template(source.getvalue(), "template.xlsx", {"{{TITLE}}": "BDBU"})
    result = load_workbook(BytesIO(output), data_only=False)
    assert result.active["A1"].value == "BDBU"
    assert result.active["A1"].font.bold is True
    assert result.active["B1"].value == "=1+1"
    assert "BDBU" in extract_template_text(output, "template.xlsx")


def test_docx_render_pipeline():
    document = Document()
    document.add_heading("BDBU 文件工具鏈", level=1)
    document.add_paragraph("這是一份渲染驗證文件。")
    source = BytesIO()
    document.save(source)
    preview = render_preview(source.getvalue(), "render-test.docx")
    assert preview["status"] == "rendered"
    assert len(preview["images"]) >= 1


def test_local_generated_content_fill_preserves_docx_layout_and_needs_no_model_mapping():
    document = Document()
    heading = document.add_heading("舊系統名稱", level=1)
    heading.runs[0].bold = True
    document.add_paragraph("舊說明")
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "舊欄位"
    table.cell(0, 1).text = "舊內容"
    source = BytesIO()
    document.save(source)
    section_id = extract_docx_section_map(source.getvalue())[0]["section_id"]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[SECTION:{section_id}]]\n# BDBU 系統\n\n新說明\n\n|欄位|內容|\n|---|---|",
    )
    result = Document(BytesIO(output))

    assert result.paragraphs[0].text == "BDBU 系統"
    assert result.paragraphs[0].style.name.startswith("Heading")
    assert result.paragraphs[0].runs[0].bold is True
    assert result.paragraphs[1].text == "新說明"
    assert result.tables[0].cell(0, 0).text == "舊欄位"
    assert result.tables[0].cell(0, 1).text == "舊內容"
    assert audit["mode"] == "local_structured_fill"
    assert audit["model_calls"] == 0
    assert audit["content_blocks"] == 2
    assert audit["cleared_slots"] == 0
    with ZipFile(BytesIO(source.getvalue())) as before, ZipFile(BytesIO(output)) as after:
        assert before.read("word/styles.xml") == after.read("word/styles.xml")


def test_docx_section_marker_maps_to_bookmark_and_package_stays_word_valid():
    document = Document()
    heading = document.add_heading("Overview", level=1)
    bookmark_start = OxmlElement("w:bookmarkStart")
    bookmark_start.set(qn("w:id"), "7")
    bookmark_start.set(qn("w:name"), "system_overview")
    heading._p.insert(0, bookmark_start)
    bookmark_end = OxmlElement("w:bookmarkEnd")
    bookmark_end.set(qn("w:id"), "7")
    heading._p.append(bookmark_end)
    document.add_paragraph("old body")
    source = BytesIO()
    document.save(source)

    section_map = extract_docx_section_map(source.getvalue())
    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        "[[SECTION:system_overview]]\n# Updated overview\nNew body",
    )

    assert section_map[0]["section_id"] == "systemoverview"
    assert section_map[0]["source"] == "bookmark"
    assert audit["matched_stable_slots"] >= 1
    assert validate_docx_package(output)["status"] == "valid"
    assert Document(BytesIO(output)).paragraphs[0].text == "Updated overview"


def test_explicit_section_update_preserves_every_unmatched_section():
    document = Document()
    document.add_heading("Target section", level=1)
    document.add_paragraph("replace me")
    document.add_heading("Protected section", level=1)
    document.add_paragraph("must remain byte-for-byte visible")
    source = BytesIO()
    document.save(source)

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        "[[SECTION:targetsection]]\n# Updated target\nnew target body",
    )
    result = Document(BytesIO(output))

    assert [paragraph.text for paragraph in result.paragraphs] == [
        "Updated target", "new target body", "Protected section", "must remain byte-for-byte visible"
    ]
    assert audit["cleared_slots"] == 0
    assert audit["preserved_slots"] == 2


def test_localized_numeric_heading_styles_and_missing_markers_are_safely_repaired():
    document = Document()
    document.add_heading("系統架構", level=1)
    document.add_paragraph("舊的架構內容")
    document.add_heading("受保護章節", level=1)
    document.add_paragraph("不得變更")
    source = BytesIO()
    document.save(source)

    # Reproduce localized Word files whose visible "Heading 1" style uses the
    # numeric internal ID "1" instead of "Heading1".
    localized = BytesIO()
    with ZipFile(BytesIO(source.getvalue()), "r") as zin, ZipFile(localized, "w") as zout:
        for item in zin.infolist():
            payload = zin.read(item.filename)
            if item.filename in {"word/document.xml", "word/styles.xml"}:
                payload = payload.replace(b'Heading1', b'1')
            zout.writestr(item, payload)

    section_map = extract_docx_section_map(localized.getvalue())
    assert [item["title"] for item in section_map] == ["系統架構", "受保護章節"]

    output, audit = apply_generated_content_to_docx(
        localized.getvalue(),
        "### 1. 系統架構\n新的架構內容",
    )
    result = Document(BytesIO(output))

    assert [paragraph.text for paragraph in result.paragraphs] == [
        "1. 系統架構", "新的架構內容", "受保護章節", "不得變更"
    ]
    assert audit["inferred_heading_sections"] == 1
    assert audit["inferred_blocks"] == 2
    assert audit["preserved_slots"] == 2
    assert validate_docx_package(output)["status"] == "valid"


def test_inferred_match_skips_unsafe_overflow_but_explicit_marker_stays_strict():
    document = Document()
    document.add_heading("Only heading", level=1)
    source = BytesIO()
    document.save(source)

    output, audit = apply_generated_content_to_docx(
        source.getvalue(), "# Only heading\nThere is no body slot"
    )
    assert [item.text for item in Document(BytesIO(output)).paragraphs] == [
        "Only heading", "There is no body slot"
    ]
    assert audit["ignored_inferred_blocks"] == 0
    assert audit["inserted_paragraphs"] == 1
    assert audit["omitted_targeted_blocks"] == 0

    explicit_output, explicit_audit = apply_generated_content_to_docx(
        source.getvalue(), "[[SECTION:onlyheading]]\n# Only heading\nThere is no body slot"
    )
    assert validate_docx_package(explicit_output)["status"] == "valid"
    assert explicit_audit["inserted_paragraphs"] == 1
    assert explicit_audit["omitted_targeted_blocks"] == 0

    fallback_output, fallback_audit = apply_generated_content_to_docx(
        source.getvalue(), "[[SECTION:missingsection]]\n# Missing\nUnsafe body"
    )
    assert validate_docx_package(fallback_output)["status"] == "valid"
    assert fallback_audit["fallback_appended_blocks"] == 2


def test_word_fill_normalizes_markdown_and_latex_before_render_qa():
    document = Document()
    document.add_heading("Flow", level=1)
    instruction = document.add_paragraph()
    instruction_run = instruction.add_run("old body 1")
    instruction_run.font.color.rgb = RGBColor(0, 0, 255)
    document.add_paragraph("old body 2")
    document.add_paragraph("old body 3")
    source = BytesIO()
    document.save(source)

    output, _audit = apply_generated_content_to_docx(
        source.getvalue(),
        "[[SECTION:flow]]\n# Flow\n| **Category** | Route |\n|---|---|\n"
        "Drug $\\rightarrow$ Factory and `inline code` with \\begin{itemize} text \\end{itemize}\n"
        "Drug \\xrightarrow{HAS_LICENSE} License\n---",
    )
    text = "\n".join(paragraph.text for paragraph in Document(BytesIO(output)).paragraphs)

    assert "**" not in text
    assert "\\rightarrow" not in text
    assert "\\begin" not in text
    assert "`" not in text
    assert "Drug → Factory" in text
    assert "Drug —HAS_LICENSE→ License" in text
    assert "---" not in text
    assert Document(BytesIO(output)).paragraphs[1].runs[0].font.color.rgb != RGBColor(0, 0, 255)


def test_word_fill_expands_overflow_with_cloned_template_paragraphs():
    document = Document()
    document.add_heading("Overview", level=1)
    document.add_paragraph("one body slot")
    source = BytesIO()
    document.save(source)

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        "[[SECTION:overview]]\n# Overview\nfirst body\nsecond body\nthird body",
    )
    result = Document(BytesIO(output))

    assert [paragraph.text for paragraph in result.paragraphs] == [
        "Overview", "first body", "second body", "third body"
    ]
    assert audit["overflow_blocks"] == 2
    assert audit["inserted_paragraphs"] == 2
    assert audit["omitted_targeted_blocks"] == 0


def test_overflow_body_does_not_clone_large_centered_display_formatting():
    document = Document()
    document.add_heading("Overview", level=1)
    display = document.add_paragraph("short display slot")
    display.alignment = WD_ALIGN_PARAGRAPH.CENTER
    display.runs[0].font.size = Pt(28)
    display.runs[0].bold = True
    source = BytesIO()
    document.save(source)

    output, _audit = apply_generated_content_to_docx(
        source.getvalue(),
        "[[SECTION:overview]]\n第一段正文\n" + "這是必須維持正常正文格式的長段落。" * 8,
    )
    result = Document(BytesIO(output))
    inserted = result.paragraphs[-1]

    assert inserted.alignment not in {WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT}
    assert inserted.runs[0].bold is not True
    assert inserted.runs[0].font.size is None or inserted.runs[0].font.size.pt <= 14
    assert audit_docx_layout(output)["status"] == "pass"


def test_blank_generated_table_is_not_counted_as_successful_write():
    document = Document()
    document.add_heading("需求", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "需求編號"
    table.cell(0, 1).text = "需求說明"
    source = BytesIO()
    document.save(source)
    contract = extract_docx_template_schema(source.getvalue())["tables"][0]

    _output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n需求編號 | 需求說明\n--- | ---\n | \n[[END_TABLE]]",
    )

    mapping = audit["table_mapping"]
    assert mapping["written_nonempty_cells"] == 0
    assert mapping["blank_requested_tables"] == [contract["table_id"]]
    assert mapping["required_failures"] == [contract["table_id"]]


def test_writer_scales_changed_table_to_page_width_and_persists_anchors():
    document = Document()
    document.add_heading("需求清單", level=1)
    table = document.add_table(rows=2, cols=4)
    for index, value in enumerate(["需求編號", "模組", "說明", "備註"]):
        table.cell(0, index).text = value
    for cell in table.rows[1].cells:
        cell.width = Inches(3)
    source = BytesIO()
    document.save(source)
    schema = extract_docx_template_schema(source.getvalue())
    contract = schema["tables"][0]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "需求編號 | 模組 | 說明 | 備註\n--- | --- | --- | ---\nR01 | 庫存 | 低庫存警示 | 必填\n[[END_TABLE]]",
    )

    assert audit["table_mapping"]["changed_tables"] == [contract["table_id"]]
    assert audit_docx_layout(output)["overwide_tables"] == []
    assert audit_docx_permanent_anchors(output, schema)["status"] == "pass"
    assert extract_docx_section_map(output)[0]["source"] == "bookmark"


def test_docx_to_pdf_conversion_uses_office_layout_engine():
    document = Document()
    document.add_heading("Template-preserving PDF", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Header A"
    table.cell(0, 1).text = "Header B"
    table.cell(1, 0).text = "Value A"
    table.cell(1, 1).text = "Value B"
    source = BytesIO()
    document.save(source)

    pdf_data, audit = convert_docx_to_pdf(source.getvalue(), "template.docx", prefer_word=False)
    reader = PdfReader(BytesIO(pdf_data))

    assert pdf_data.startswith(b"%PDF")
    assert audit["engine"] == "libreoffice"
    assert "ReportLab" not in str(reader.metadata.producer or "")
    assert "Template-preserving PDF" in (reader.pages[0].extract_text() or "")


def test_duplicate_heading_titles_compile_to_distinct_permanent_section_ids():
    source = Document()
    source.add_heading("需求說明", level=1)
    source.add_paragraph("第一個定位")
    source.add_heading("需求說明", level=1)
    source.add_paragraph("第二個定位")
    stream = BytesIO()
    source.save(stream)

    section_map = extract_docx_section_map(stream.getvalue())
    matching = [item for item in section_map if item["base_section_id"] == "需求說明"]

    assert len(matching) == 2
    assert len({item["section_id"] for item in matching}) == 2
    assert all(item["collision_resolved"] for item in matching)
    assert all(item["permanent_id"].startswith("S") for item in matching)


def test_word_writer_preserves_mixed_run_formatting_during_replacement():
    source = Document()
    source.add_heading("Format", level=1)
    paragraph = source.add_paragraph()
    first = paragraph.add_run("AAAA")
    first.bold = True
    first.font.name = "Arial"
    second = paragraph.add_run("BBBB")
    second.italic = True
    second.font.name = "Times New Roman"
    stream = BytesIO()
    source.save(stream)

    output, _audit = apply_generated_content_to_docx(
        stream.getvalue(), "[[SECTION:format]]\n混合格式 replacement text"
    )
    rendered = Document(BytesIO(output)).paragraphs[1]

    assert rendered.text == "混合格式 replacement text"
    assert rendered.runs[0].text and rendered.runs[0].bold is True
    assert rendered.runs[0].font.name == "Arial"
    assert rendered.runs[1].text and rendered.runs[1].italic is True
    assert rendered.runs[1].font.name == "Times New Roman"


def test_docx_font_audit_reports_explicit_fonts():
    source = Document()
    run = source.add_paragraph().add_run("font audit")
    run.font.name = "Arial"
    stream = BytesIO()
    source.save(stream)

    audit = audit_docx_fonts(stream.getvalue())

    assert "Arial" in audit["requested_fonts"]
    assert audit["status"] in {"pass", "warning", "not_available"}


def test_strict_layout_reports_overflow_without_inserting_or_condensing_paragraphs():
    source = Document()
    source.add_heading("Strict", level=1)
    source.add_paragraph("single slot")
    stream = BytesIO()
    source.save(stream)

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        "[[SECTION:strict]]\nfirst\nsecond\nthird",
        document_strategy="嚴格版面",
    )

    assert [item.text for item in Document(BytesIO(output)).paragraphs] == ["Strict", "first"]
    assert audit["inserted_paragraphs"] == 0
    assert audit["omitted_targeted_blocks"] == 2


def test_semantic_table_mapping_writes_each_field_to_its_column_and_expands_rows():
    document = Document()
    document.add_heading("需求清單", level=1)
    document.add_paragraph("舊說明")
    table = document.add_table(rows=2, cols=4)
    for column, value in enumerate(["需求編號", "功能模組", "需求說明", "備註"]):
        table.cell(0, column).text = value
    for column in range(4):
        table.cell(1, column).text = "舊值"
    source = BytesIO()
    document.save(source)
    schema = extract_docx_template_schema(source.getvalue())
    table_id = schema["tables"][0]["table_id"]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{table_id}]]\n"
        "| requirement_id | module | description | notes |\n"
        "|---|---|---|---|\n"
        "| R-001 | 庫存 | 低庫存預警 | 第一筆 |\n"
        "| R-002 | 採購 | 自動補貨 | 第二筆 |\n"
        "[[END_TABLE]]",
    )
    result = Document(BytesIO(output))

    assert len(result.tables[0].rows) == 3
    assert [cell.text for cell in result.tables[0].rows[1].cells] == [
        "R-001", "庫存", "低庫存預警", "第一筆"
    ]
    assert [cell.text for cell in result.tables[0].rows[2].cells] == [
        "R-002", "採購", "自動補貨", "第二筆"
    ]
    assert audit["table_mapping"]["unmatched_fields"] == []
    assert audit["permanent_ids"]["tables"] == 1
    assert validate_docx_package(output)["status"] == "valid"


def test_document_strategies_have_distinct_overflow_behavior():
    document = Document()
    document.add_heading("Overview", level=1)
    document.add_paragraph("one body slot")
    source = BytesIO()
    document.save(source)
    content = "[[SECTION:overview]]\n# Overview\nfirst\nsecond\nthird"

    complete, complete_audit = apply_generated_content_to_docx(
        source.getvalue(), content, document_strategy="完整內容優先"
    )
    layout, layout_audit = apply_generated_content_to_docx(
        source.getvalue(), content, document_strategy="版面優先"
    )
    summary, summary_audit = apply_generated_content_to_docx(
        source.getvalue(), content + ("\n" + "很長內容" * 100), document_strategy="摘要優先"
    )

    assert len(Document(BytesIO(complete)).paragraphs) == 4
    assert len(Document(BytesIO(layout)).paragraphs) == 2
    assert "second" in Document(BytesIO(layout)).paragraphs[1].text
    assert len(Document(BytesIO(summary)).paragraphs[1].text) <= 320
    assert complete_audit["inserted_paragraphs"] == 2
    assert layout_audit["strategy_condensed_blocks"] == 2
    assert summary_audit["strategy_condensed_blocks"] >= 3


def test_key_value_form_table_maps_fields_by_row_without_treating_it_as_records():
    document = Document()
    document.add_heading("封面資料", level=1)
    document.add_paragraph("舊說明")
    table = document.add_table(rows=2, cols=4)
    values = [
        ["產品代號", "", "版本", ""],
        ["系統名稱", "", "負責單位", ""],
    ]
    for row_index, row in enumerate(values):
        for column, value in enumerate(row):
            table.cell(row_index, column).text = value
    source = BytesIO()
    document.save(source)
    schema = extract_docx_template_schema(source.getvalue())
    contract = schema["tables"][0]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "| 產品代號 | 版本 | 系統名稱 | 負責單位 |\n"
        "|---|---|---|---|\n"
        "| P001 | 5.2 | 智慧監測 | BDBU |\n"
        "[[END_TABLE]]",
    )
    result = Document(BytesIO(output)).tables[0]

    assert contract["layout"] == "form"
    assert [cell.text for cell in result.rows[0].cells] == ["產品代號", "P001", "版本", "5.2"]
    assert [cell.text for cell in result.rows[1].cells] == ["系統名稱", "智慧監測", "負責單位", "BDBU"]
    assert audit["table_mapping"]["unmatched_fields"] == []


def test_complete_strategy_repeats_form_table_for_multiple_records():
    document = Document()
    document.add_heading("功能規格", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "功能代碼"
    table.cell(0, 1).text = ""
    table.cell(1, 0).text = "功能名稱"
    table.cell(1, 1).text = ""
    source = BytesIO()
    document.save(source)
    contract = extract_docx_template_schema(source.getvalue())["tables"][0]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "| 功能代碼 | 功能名稱 |\n"
        "|---|---|\n"
        "| F01 | 帳號維護 |\n"
        "| F02 | 功能維護 |\n"
        "[[END_TABLE]]",
        document_strategy="完整內容優先",
    )
    result = Document(BytesIO(output))

    assert len(result.tables) == 2
    assert result.tables[0].cell(0, 1).text == "F01"
    assert result.tables[0].cell(1, 1).text == "帳號維護"
    assert result.tables[1].cell(0, 1).text == "F02"
    assert result.tables[1].cell(1, 1).text == "功能維護"
    assert audit["table_mapping"]["inserted_tables"] == 1
    assert audit["table_mapping"]["strategy_omitted_rows"] == 0
    fidelity = audit_docx_template_fidelity(
        source.getvalue(), output, allow_structural_growth=True
    )
    assert fidelity["structures"]["tables"] == 2


def test_image_asset_protocol_inserts_caption_and_resolves_cross_reference():
    document = Document()
    document.add_heading("Architecture", level=1)
    document.add_paragraph("old body")
    source = BytesIO()
    document.save(source)
    section_id = extract_docx_section_map(source.getvalue())[0]["section_id"]
    png = BytesIO()
    Image.new("RGB", (160, 90), "navy").save(png, format="PNG")
    content = (
        f"[[SECTION:{section_id}]]\n# Architecture\n"
        f"系統架構如 [[REF:architecture.png]] 所示。\n"
        f"[[IMAGE:{section_id}|architecture.png|系統架構圖]]"
    )

    with_image, transformed, image_audit = insert_document_assets(
        source.getvalue(), content,
        [{"name": "architecture.png", "data": png.getvalue(), "mime": "image/png"}],
    )
    output, _ = apply_generated_content_to_docx(with_image, transformed)
    navigation = audit_document_navigation(output)
    result = Document(BytesIO(output))

    assert image_audit["inserted"] == 1
    assert image_audit["resolved_references"] == 1
    assert any("圖 1" in paragraph.text for paragraph in result.paragraphs)
    assert navigation["figures"] == 1
    assert navigation["captions"] == 1
    assert navigation["unresolved_image_markers"] == 0


def test_unknown_generated_table_is_preserved_as_section_paragraphs():
    from src.bdbu_agent.office_toolchain import normalize_generated_table_contracts

    content = (
        "[[SECTION:overview]]\n"
        "[[TABLE:invented_table]]\n"
        "欄位 | 內容\n"
        "--- | ---\n"
        "A | 必須保留\n"
        "[[END_TABLE]]"
    )
    transformed, audit = normalize_generated_table_contracts(content, [])

    assert "[[TABLE:invented_table]]" not in transformed
    assert "欄位：A；內容：必須保留" in transformed
    assert audit["converted_count"] == 1


def test_table_parser_accepts_contract_rows_without_outer_pipes():
    document = Document()
    document.add_heading("需求清單", level=1)
    document.add_paragraph("舊說明")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "需求編號"
    table.cell(0, 1).text = "需求說明"
    source = BytesIO()
    document.save(source)
    table_id = extract_docx_template_schema(source.getvalue())["tables"][0]["table_id"]

    output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{table_id}]]\nrequirement_id | description\n--- | ---\nR-1 | 可正確寫入\n[[END_TABLE]]",
    )

    assert "可正確寫入" in Document(BytesIO(output)).tables[0].cell(1, 1).text
    assert audit["table_mapping"]["written_cells"] >= 2


def test_uncontracted_inline_markdown_table_is_preserved_as_section_paragraphs():
    from src.bdbu_agent.office_toolchain import normalize_generated_table_contracts

    content = (
        "[[SECTION:integration]]\n"
        "介接明細\n"
        "|來源系統|介接方式|同步頻率|\n"
        "|---|---|---|\n"
        "|藥品追溯系統|DB Table View|每日 23:00|\n"
        "後續說明"
    )

    transformed, audit = normalize_generated_table_contracts(content, [])

    assert "|來源系統|" not in transformed
    assert "來源系統：藥品追溯系統" in transformed
    assert "介接方式：DB Table View" in transformed
    assert "同步頻率：每日 23:00" in transformed
    assert "後續說明" in transformed
    assert audit["converted_inline_count"] == 1


def test_unmatched_explicit_section_is_preserved_at_document_end():
    document = Document()
    document.add_heading("現有章節", level=1)
    document.add_paragraph("現有內容")
    source = BytesIO()
    document.save(source)

    output, audit = apply_generated_content_to_docx(
        source.getvalue(), "[[SECTION:missing-section]]\n不可遺失的新內容"
    )

    rendered = Document(BytesIO(output))
    assert "不可遺失的新內容" in "\n".join(p.text for p in rendered.paragraphs)
    assert audit["fallback_appended_blocks"] == 1
