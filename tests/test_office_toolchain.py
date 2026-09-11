from io import BytesIO
from copy import copy
from pathlib import Path
from zipfile import ZipFile

import pytest
from docx import Document
from docx.shared import RGBColor, Inches, Pt
from docx.enum.section import WD_ORIENT, WD_SECTION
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
    extract_docx_position_map,
    extract_docx_template_schema,
    insert_document_assets,
    audit_document_navigation,
    extract_template_text,
    render_preview,
    preflight_docx_template,
    substitute_unavailable_docx_fonts,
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
    assert audit["compiled_data"] == source.getvalue()


def test_format_instruction_table_is_inventory_only_and_never_writable():
    document = Document()
    document.add_heading("需求說明表格式說明", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "欄位"
    table.cell(0, 1).text = "說明"
    stream = BytesIO()
    document.save(stream)

    schema = extract_docx_template_schema(stream.getvalue())
    contract = schema["tables"][0]

    assert contract["role"] == "instructional"
    assert contract["writable"] is False
    assert contract["required"] is False


def test_docx_preflight_repairs_duplicate_zero_nonvisual_ids_before_strict_validation():
    document = Document()
    paragraph = document.add_paragraph("drawing ids")
    for _index in range(2):
        drawing = OxmlElement("w:drawing")
        inline = OxmlElement("wp:inline")
        doc_property = OxmlElement("wp:docPr")
        doc_property.set("id", "0")
        doc_property.set("name", "duplicate")
        picture = OxmlElement("pic:pic")
        picture_property = OxmlElement("pic:cNvPr")
        picture_property.set("id", "0")
        picture_property.set("name", "duplicate")
        picture.append(picture_property)
        inline.extend([doc_property, picture])
        drawing.append(inline)
        paragraph._p.append(drawing)
    stream = BytesIO()
    document.save(stream)

    audit = preflight_docx_template(stream.getvalue(), "repairable.docx")

    assert audit["compatible"] is True
    assert audit["template_repairs"]["count"] == 4
    assert any("重新編號" in warning for warning in audit["warnings"])
    assert validate_docx_package(audit["compiled_data"])["status"] == "valid"


@pytest.mark.integration
def test_real_cp4111_template_is_repaired_without_mocking_preflight(cp4111_template_path):
    path = cp4111_template_path

    audit = preflight_docx_template(path.read_bytes(), path.name)

    assert audit["compatible"] is True
    assert audit["template_repairs"]["count"] >= 1
    assert validate_docx_package(audit["compiled_data"])["status"] == "valid"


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


@pytest.mark.office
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


def test_existing_display_slot_receiving_long_body_keeps_text_with_readable_format():
    document = Document()
    document.add_heading("Overview", level=1)
    slot = document.add_paragraph("目錄")
    slot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    slot.runs[0].font.size = Pt(18)
    source = BytesIO()
    document.save(source)
    text = "壹、概述 貳、工作計畫項目 參、軟硬體運轉平台環境及架構 " * 8
    output, audit = apply_generated_content_to_docx(
        source.getvalue(), "[[SECTION:overview]]\n" + text,
    )
    result = Document(BytesIO(output))
    assert result.paragraphs[1].text == text.strip()
    assert result.paragraphs[1].alignment == WD_ALIGN_PARAGRAPH.LEFT
    assert result.paragraphs[1].runs[0].font.size.pt == 12
    assert audit["normalized_body_slots"] == 1
    assert audit_docx_layout(output)["status"] == "pass"
    assert result.paragraphs[0].text == "Overview"


def test_existing_short_display_slot_retains_template_format():
    document = Document()
    document.add_heading("Overview", level=1)
    slot = document.add_paragraph("封面")
    slot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    slot.runs[0].font.size = Pt(18)
    source = BytesIO()
    document.save(source)
    output, audit = apply_generated_content_to_docx(source.getvalue(), "[[SECTION:overview]]\n新封面")
    result = Document(BytesIO(output))
    assert result.paragraphs[1].alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert result.paragraphs[1].runs[0].font.size.pt == 18
    assert audit["normalized_body_slots"] == 0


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


def test_optional_unchanged_table_is_verified_without_blocking_delivery():
    document = Document()
    document.add_heading("文件資訊", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "版次"
    table.cell(0, 1).text = "修訂說明"
    table.cell(1, 0).text = "0.1"
    table.cell(1, 1).text = "初版草稿"
    source = BytesIO()
    document.save(source)
    contract = extract_docx_template_schema(source.getvalue())["tables"][0]
    contract["required"] = False
    for field in contract["fields"]:
        field["required"] = False

    _output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "版次 | 修訂說明\n--- | ---\n0.1 | 初版草稿\n[[END_TABLE]]",
    )

    mapping = audit["table_mapping"]
    assert mapping["matched_tables"] == 1
    assert mapping["verified_unchanged_tables"] == [contract["table_id"]]
    assert mapping["unchanged_requested_tables"] == []
    assert mapping["required_failures"] == []
    assert audit["omitted_targeted_blocks"] == 0


def test_optional_blank_table_is_diagnostic_not_a_blocker():
    document = Document()
    document.add_heading("文件資訊", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "制定人"
    table.cell(0, 1).text = "核准人"
    table.cell(1, 0).text = "既有資料"
    source = BytesIO()
    document.save(source)
    contract = extract_docx_template_schema(source.getvalue())["tables"][0]
    assert contract["required"] is False

    _output, audit = apply_generated_content_to_docx(
        source.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "制定人 | 核准人\n--- | ---\n | \n[[END_TABLE]]",
    )

    mapping = audit["table_mapping"]
    assert mapping["optional_blank_tables"] == [contract["table_id"]]
    assert mapping["blank_requested_tables"] == []
    assert mapping["required_failures"] == []
    assert audit["omitted_targeted_blocks"] == 0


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


def test_records_table_repeats_header_when_it_flows_to_another_page():
    document = Document()
    document.add_heading("需求清單", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "需求編號"
    table.cell(0, 1).text = "需求說明"
    stream = BytesIO()
    document.save(stream)
    contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "需求編號 | 需求說明\n--- | ---\n"
        + "\n".join(f"REQ-{index:02d} | 說明 {index}" for index in range(1, 41))
        + "\n[[END_TABLE]]",
    )

    from lxml import etree
    with ZipFile(BytesIO(output)) as archive:
        root = etree.fromstring(archive.read("word/document.xml"))
    markers = root.xpath(
        "//*[local-name()='tbl'][1]/*[local-name()='tr'][1]/*[local-name()='trPr']/*[local-name()='tblHeader']"
    )
    assert markers
    assert audit["table_mapping"]["repeating_header_tables"] == [contract["table_id"]]


def test_table_width_uses_its_own_section_and_unchanged_table_grid_is_not_rewritten():
    document = Document()
    first_section = document.sections[0]
    first_section.orientation = WD_ORIENT.LANDSCAPE
    first_section.page_width = Inches(11)
    first_section.page_height = Inches(8.5)
    document.add_heading("Landscape", level=1)
    landscape_table = document.add_table(rows=2, cols=2)
    landscape_table.cell(0, 0).text = "name"
    landscape_table.cell(0, 1).text = "description"
    for cell in landscape_table.rows[1].cells:
        cell.text = ""
        cell.width = Inches(4)
    document.add_section(WD_SECTION.NEW_PAGE)
    document.add_heading("Portrait", level=1)
    portrait_table = document.add_table(rows=2, cols=2)
    portrait_table.cell(0, 0).text = "key"
    portrait_table.cell(0, 1).text = "value"
    portrait_table.cell(1, 0).text = "existing"
    portrait_table.cell(1, 1).text = "must stay"
    for cell in portrait_table.rows[1].cells:
        cell.width = Inches(4)
    stream = BytesIO()
    document.save(stream)
    contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    def grids(data):
        from lxml import etree
        with ZipFile(BytesIO(data)) as archive:
            root = etree.fromstring(archive.read("word/document.xml"))
        return [
            table.xpath(".//*[local-name()='gridCol']/@w:w", namespaces={
                "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
            })
            for table in root.xpath("//*[local-name()='body']/*[local-name()='tbl']")
        ]

    before_grids = grids(stream.getvalue())
    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\nname | description\n--- | ---\nA | B\n[[END_TABLE]]",
    )
    after_grids = grids(output)
    geometry = audit["table_mapping"]["geometry"][0]

    assert geometry["usable_width"] > 10_000
    assert geometry["changed"] is False
    assert after_grids[1] == before_grids[1]


@pytest.mark.office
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


def test_duplicate_heading_collision_ids_survive_write_and_position_round_trip():
    source = Document()
    source.add_heading("需求說明", level=1)
    source.add_paragraph("第一個定位")
    source.add_heading("需求說明", level=1)
    source.add_paragraph("第二個定位")
    stream = BytesIO()
    source.save(stream)
    original_sections = extract_docx_section_map(stream.getvalue())
    section_ids = [item["section_id"] for item in original_sections]

    output, _audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[SECTION:{section_ids[0]}]]\n第一章新內容\n"
        f"[[SECTION:{section_ids[1]}]]\n第二章新內容",
    )
    round_trip_ids = [item["section_id"] for item in extract_docx_section_map(output)]
    positions = extract_docx_position_map(output)["sections"]

    assert round_trip_ids == section_ids
    assert "第一章新內容" in positions[section_ids[0]]
    assert "第二章新內容" in positions[section_ids[1]]
    assert validate_docx_package(output)["status"] == "valid"


def test_front_matter_table_has_synthetic_section_and_is_filled_without_appending_to_end():
    source = Document()
    source.add_paragraph("封面摘要")
    table = source.add_table(rows=2, cols=4)
    for row, labels in zip(table.rows, (("專案名稱", "", "版本", ""), ("負責單位", "", "日期", ""))):
        for cell, value in zip(row.cells, labels):
            cell.text = value
    source.add_heading("本文", level=1)
    source.add_paragraph("本文舊內容")
    stream = BytesIO()
    source.save(stream)
    schema = extract_docx_template_schema(stream.getvalue())
    front = schema["sections"][0]
    contract = front["tables"][0]
    fields = [field["field_id"] for field in contract["fields"]]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        "[[SECTION:document]]\n封面新摘要\n"
        f"[[TABLE:{contract['table_id']}]]\n"
        + " | ".join(fields)
        + "\n"
        + " | ".join("---" for _ in fields)
        + "\n藥品監測 | 5.1 | BDBU | 2026-08-28\n[[END_TABLE]]",
    )
    result = Document(BytesIO(output))
    position_map = extract_docx_position_map(output)

    assert front["section_id"] == "document" and front["synthetic"] is True
    assert contract["required"] is True
    assert result.paragraphs[0].text == "封面新摘要"
    assert result.paragraphs[-1].text == "本文舊內容"
    assert audit["table_mapping"]["required_failures"] == []
    assert "藥品監測" in position_map["tables"][contract["table_id"]]
    assert audit_docx_permanent_anchors(output, schema)["status"] == "pass"


def test_gridspan_record_table_maps_logical_columns_without_overwriting_middle_cell():
    source = Document()
    source.add_heading("需求", level=1)
    table = source.add_table(rows=2, cols=3)
    merged_header = table.cell(0, 0).merge(table.cell(0, 1))
    merged_header.text = "需求摘要"
    table.cell(0, 2).text = "Owner"
    for cell in table.rows[1].cells:
        cell.text = ""
    stream = BytesIO()
    source.save(stream)
    contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        + " | ".join(field["field_id"] for field in contract["fields"])
        + "\n--- | ---\n供應風險預警 | BDBU\n[[END_TABLE]]",
    )
    result = Document(BytesIO(output))

    assert contract["layout"] == "records"
    assert [field["grid_column"] for field in contract["fields"]] == [0, 2]
    assert result.tables[0].cell(1, 0).text == "供應風險預警"
    assert result.tables[0].cell(1, 1).text == ""
    assert result.tables[0].cell(1, 2).text == "BDBU"
    assert audit["table_mapping"]["unmatched_fields"] == []


def test_vmerge_continuation_is_never_overwritten_as_an_independent_record_cell():
    source = Document()
    source.add_heading("垂直合併", level=1)
    table = source.add_table(rows=3, cols=2)
    table.cell(0, 0).text = "id"
    table.cell(0, 1).text = "description"
    table.cell(1, 0).merge(table.cell(2, 0)).text = ""
    table.cell(1, 1).text = ""
    table.cell(2, 1).text = ""
    stream = BytesIO()
    source.save(stream)
    contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "id | description\n--- | ---\nR1 | first\nR2 | second\n[[END_TABLE]]",
    )
    result = Document(BytesIO(output))
    unmatched = audit["table_mapping"]["unmatched_fields"]

    assert contract["has_vertical_merge"] is True
    assert contract["required"] is False
    assert result.tables[0].cell(1, 0).text == "R1"
    assert "R2" not in result.tables[0].cell(2, 0).text
    assert any(item["field"] == "id" for item in unmatched)


def test_exact_table_id_wins_when_normalized_aliases_collide():
    source = Document()
    source.add_heading("資料", level=1)
    for table_id in ("risk-table", "risktable"):
        table = source.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "value"
        table.cell(0, 1).text = "note"
        table.cell(1, 0).text = ""
        table.cell(1, 1).text = ""
        caption = OxmlElement("w:tblCaption")
        caption.set(qn("w:val"), f"BDBU_TABLE:{table_id}")
        table._tbl.tblPr.append(caption)
    stream = BytesIO()
    source.save(stream)

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        "[[TABLE:risk-table]]\nvalue | note\n--- | ---\nfirst only | selected\n[[END_TABLE]]",
    )
    result = Document(BytesIO(output))

    assert result.tables[0].cell(1, 0).text == "first only"
    assert result.tables[1].cell(1, 0).text == ""
    assert audit["table_mapping"]["matched_tables"] == 1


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


def test_missing_docx_font_is_deterministically_substituted_in_compiled_copy(monkeypatch):
    source = Document()
    run = source.add_paragraph().add_run("字型替代")
    run.font.name = "華康隸書體"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "華康隸書體")
    stream = BytesIO()
    source.save(stream)
    monkeypatch.setattr(
        "src.bdbu_agent.office_toolchain._installed_font_names",
        lambda: {"dfkai-sb", "microsoft jhenghei", "arial", "courier"},
    )

    output, substitution = substitute_unavailable_docx_fonts(stream.getvalue())
    preflight = preflight_docx_template(stream.getvalue(), "missing-font.docx")

    assert substitution["status"] == "pass"
    assert substitution["substitutions"] == {"華康隸書體": "DFKai-SB"}
    assert substitution["changed_nodes"] > 0
    assert audit_docx_fonts(output)["missing_fonts"] == []
    assert preflight["missing_fonts"] == []
    assert preflight["font_substitution"]["substitutions"] == {
        "華康隸書體": "DFKai-SB"
    }
    assert validate_docx_package(preflight["compiled_data"])["status"] == "valid"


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


def test_sdt_wrapped_table_uses_same_schema_writer_and_round_trip_locator():
    document = Document()
    document.add_heading("需求表", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "name"
    table.cell(0, 1).text = "description"
    table.cell(1, 0).text = "old"
    table.cell(1, 1).text = "old description"
    table_xml = table._tbl
    parent = table_xml.getparent()
    position = parent.index(table_xml)
    parent.remove(table_xml)
    sdt = OxmlElement("w:sdt")
    properties = OxmlElement("w:sdtPr")
    identifier = OxmlElement("w:id")
    identifier.set(qn("w:val"), "91")
    properties.append(identifier)
    content = OxmlElement("w:sdtContent")
    content.append(table_xml)
    sdt.extend([properties, content])
    parent.insert(position, sdt)
    stream = BytesIO()
    document.save(stream)

    schema = extract_docx_template_schema(stream.getvalue())
    table_id = schema["tables"][0]["table_id"]
    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{table_id}]]\n|name|description|\n|---|---|\n|New|Written through SDT|\n[[END_TABLE]]",
    )
    positions = extract_docx_position_map(output)

    assert audit["table_mapping"]["matched_tables"] == 1
    assert "New" in positions["tables"][table_id]
    assert "Written through SDT" in positions["tables"][table_id]
    assert validate_docx_package(output)["status"] == "valid"


def test_filled_form_round_trip_uses_immutable_schema_for_cloned_occurrences():
    document = Document()
    document.add_heading("人員資料", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "姓名"
    table.cell(0, 1).text = ""
    table.cell(1, 0).text = "部門"
    table.cell(1, 1).text = ""
    stream = BytesIO()
    document.save(stream)
    schema = extract_docx_template_schema(stream.getvalue())
    contract = schema["tables"][0]
    assert contract["layout"] == "form"

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{contract['table_id']}]]\n"
        "|姓名|部門|\n|---|---|\n|王小明|BDBU|\n|陳小華|GSS|\n[[END_TABLE]]",
    )
    positions = extract_docx_position_map(output, template_schema=schema)
    cells = positions["table_cells"][contract["table_id"]]

    assert audit["table_mapping"]["inserted_tables"] == 1
    assert [
        (item["record_index"], item["field_id"], item["text"]) for item in cells
    ] == [
        (0, "姓名", "王小明"),
        (0, "部門", "BDBU"),
        (1, "姓名", "陳小華"),
        (1, "部門", "GSS"),
    ]
    assert validate_docx_package(output)["status"] == "valid"


def test_cell_writer_clears_all_old_paragraphs_instead_of_leaking_tail_text():
    document = Document()
    document.add_heading("資料表", level=1)
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "name"
    table.cell(0, 1).text = "description"
    table.cell(1, 0).text = "old name"
    table.cell(1, 1).text = "OLD_ONE"
    table.cell(1, 1).add_paragraph("OLD_TWO")
    stream = BytesIO()
    document.save(stream)
    table_id = extract_docx_template_schema(stream.getvalue())["tables"][0]["table_id"]

    output, _audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{table_id}]]\n|name|description|\n|---|---|\n|New|NEW_ONLY|\n[[END_TABLE]]",
    )
    result = Document(BytesIO(output))

    assert result.tables[0].cell(1, 1).text.strip() == "NEW_ONLY"
    assert "OLD_ONE" not in result.tables[0].cell(1, 1).text
    assert "OLD_TWO" not in result.tables[0].cell(1, 1).text


def test_cloned_form_tables_reassign_bookmark_sdt_drawing_and_paragraph_ids():
    document = Document()
    document.add_heading("人員", level=1)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "name"
    value_paragraph = table.cell(0, 1).paragraphs[0]._p
    run_sdt = OxmlElement("w:sdt")
    sdt_properties = OxmlElement("w:sdtPr")
    sdt_id = OxmlElement("w:id")
    sdt_id.set(qn("w:val"), "42")
    sdt_properties.append(sdt_id)
    data_binding = OxmlElement("w:dataBinding")
    data_binding.set(qn("w:xpath"), "/root/name")
    sdt_properties.append(data_binding)
    sdt_content = OxmlElement("w:sdtContent")
    sdt_content.append(OxmlElement("w:r"))
    run_sdt.extend([sdt_properties, sdt_content])
    value_paragraph.append(run_sdt)
    label_paragraph = table.cell(0, 0).paragraphs[0]._p
    label_paragraph.set(qn("w14:paraId"), "A1B2C3D4")
    bookmark_start = OxmlElement("w:bookmarkStart")
    bookmark_start.set(qn("w:id"), "5")
    bookmark_start.set(qn("w:name"), "label_anchor")
    bookmark_end = OxmlElement("w:bookmarkEnd")
    bookmark_end.set(qn("w:id"), "5")
    label_paragraph.insert(0, bookmark_start)
    label_paragraph.append(bookmark_end)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), "label_anchor")
    hyperlink_run = OxmlElement("w:r")
    hyperlink_text = OxmlElement("w:t")
    hyperlink_text.text = ""
    hyperlink_run.append(hyperlink_text)
    hyperlink.append(hyperlink_run)
    label_paragraph.append(hyperlink)
    field_run = OxmlElement("w:r")
    instruction = OxmlElement("w:instrText")
    instruction.text = " REF label_anchor "
    field_run.append(instruction)
    label_paragraph.append(field_run)
    drawing = OxmlElement("w:drawing")
    drawing_property = OxmlElement("wp:docPr")
    drawing_property.set("id", "7")
    drawing_property.set("name", "label drawing")
    drawing.append(drawing_property)
    label_paragraph.append(drawing)
    stream = BytesIO()
    document.save(stream)
    table_id = extract_docx_template_schema(stream.getvalue())["tables"][0]["table_id"]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{table_id}]]\n|name|\n|---|\n|Alice|\n|Bob|\n[[END_TABLE]]",
    )

    assert audit["table_mapping"]["inserted_tables"] == 1
    assert validate_docx_package(output)["status"] == "valid"
    with ZipFile(BytesIO(output)) as archive:
        from lxml import etree
        root = etree.fromstring(archive.read("word/document.xml"))
    id_groups = [
        root.xpath("//*[local-name()='sdtPr']/*[local-name()='id']/@w:val", namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}),
        root.xpath("//*[local-name()='bookmarkStart']/@w:id", namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}),
        root.xpath("//*[local-name()='docPr']/@id"),
        root.xpath("//*[local-name()='p']/@w14:paraId", namespaces={"w14": "http://schemas.microsoft.com/office/word/2010/wordml"}),
    ]
    for values in id_groups:
        assert len(values) == len(set(values))
    assert root.xpath("count(//*[local-name()='dataBinding'])") == 0.0
    tables = root.xpath("//*[local-name()='body']/*[local-name()='tbl']")
    assert len(tables) == 2
    for cloned_table in tables:
        bookmark_name = cloned_table.xpath(
            "string(.//*[local-name()='bookmarkStart'][1]/@w:name)",
            namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"},
        )
        assert cloned_table.xpath(
            "string(.//*[local-name()='hyperlink'][1]/@w:anchor)",
            namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"},
        ) == bookmark_name
        assert bookmark_name in "".join(cloned_table.xpath(".//*[local-name()='instrText']/text()"))


def test_cloned_nested_table_caption_skips_existing_clone_id_collision():
    document = Document()
    document.add_heading("人員", level=1)
    outer = document.add_table(rows=1, cols=2)
    outer.cell(0, 0).text = "name"
    outer.cell(0, 1).text = ""
    nested = outer.cell(0, 1).add_table(rows=1, cols=1)
    nested.cell(0, 0).text = ""
    nested_caption = OxmlElement("w:tblCaption")
    nested_caption.set(qn("w:val"), "BDBU_TABLE:nested")
    nested._tbl.tblPr.append(nested_caption)
    reserved = document.add_table(rows=1, cols=1)
    reserved.cell(0, 0).text = "reserved"
    reserved_caption = OxmlElement("w:tblCaption")
    reserved_caption.set(qn("w:val"), "BDBU_TABLE:nested__clone_1")
    reserved._tbl.tblPr.append(reserved_caption)
    stream = BytesIO()
    document.save(stream)
    outer_contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        f"[[TABLE:{outer_contract['table_id']}]]\n"
        "name | unused\n--- | ---\nAlice | x\nBob | y\n[[END_TABLE]]",
    )
    with ZipFile(BytesIO(output)) as archive:
        from lxml import etree
        root = etree.fromstring(archive.read("word/document.xml"))
    captions = root.xpath(
        "//*[local-name()='tblCaption']/@w:val",
        namespaces={"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"},
    )

    assert audit["table_mapping"]["inserted_tables"] == 1
    assert "BDBU_TABLE:nested__clone_1" in captions
    assert "BDBU_TABLE:nested__clone_2" in captions
    assert validate_docx_package(output)["status"] == "valid"


def test_docx_package_validator_rejects_missing_relationship_and_duplicate_bookmarks():
    document = Document()
    paragraph = document.add_paragraph("body")
    for name in ("one", "two"):
        start = OxmlElement("w:bookmarkStart")
        start.set(qn("w:id"), "12")
        start.set(qn("w:name"), name)
        end = OxmlElement("w:bookmarkEnd")
        end.set(qn("w:id"), "12")
        paragraph._p.extend([start, end])
    stream = BytesIO()
    document.save(stream)
    with pytest.raises(ValueError, match="bookmark"):
        validate_docx_package(stream.getvalue())

    clean = Document()
    clean.add_paragraph("body")
    clean_stream = BytesIO()
    clean.save(clean_stream)
    damaged = BytesIO()
    with ZipFile(BytesIO(clean_stream.getvalue()), "r") as source, ZipFile(damaged, "w") as target:
        for item in source.infolist():
            payload = source.read(item.filename)
            if item.filename == "word/_rels/document.xml.rels":
                payload = payload.replace(b'Target="styles.xml"', b'Target="missing-styles.xml"')
            target.writestr(item, payload)
    with pytest.raises(ValueError, match="relationship target"):
        validate_docx_package(damaged.getvalue())


def test_table_caption_declares_required_fields_min_rows_and_column_contract():
    document = Document()
    document.add_heading("人員", level=1)
    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "name"
    table.cell(0, 1).text = "description"
    caption = OxmlElement("w:tblCaption")
    caption.set(
        qn("w:val"),
        "BDBU_TABLE:people;required=true;min_rows=2;required_fields=name",
    )
    table._tbl.tblPr.append(caption)
    stream = BytesIO()
    document.save(stream)

    contract = extract_docx_template_schema(stream.getvalue())["tables"][0]

    assert contract["table_id"] == "people"
    assert contract["required"] is True
    assert contract["min_rows"] == 2
    assert contract["columns"] == 2
    assert [field["field_id"] for field in contract["fields"] if field["required"]] == ["name"]
    _output, audit = apply_generated_content_to_docx(
        stream.getvalue(),
        "[[TABLE:people]]\n|name|description|\n|---|---|\n|Alice|Owner|\n[[END_TABLE]]",
    )
    assert audit["table_mapping"]["min_rows_failures"] == [
        {"table_id": "people", "required": 2, "actual": 1}
    ]
