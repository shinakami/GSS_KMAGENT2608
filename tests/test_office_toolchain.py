from io import BytesIO
from copy import copy
from zipfile import ZipFile

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from openpyxl import Workbook, load_workbook
from pypdf import PdfReader

from src.bdbu_agent.office_toolchain import (
    apply_generated_content_to_docx,
    apply_template,
    convert_docx_to_pdf,
    extract_docx_section_map,
    extract_template_text,
    render_preview,
    validate_docx_package,
)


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
    assert result.tables[0].cell(0, 0).text == "欄位"
    assert result.tables[0].cell(0, 1).text == "內容"
    assert audit["mode"] == "local_structured_fill"
    assert audit["model_calls"] == 0
    assert audit["content_blocks"] == 4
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
