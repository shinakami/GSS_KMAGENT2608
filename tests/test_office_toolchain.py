from io import BytesIO
from copy import copy
from zipfile import ZipFile

from docx import Document
from openpyxl import Workbook, load_workbook

from src.bdbu_agent.office_toolchain import apply_template, extract_template_text, render_preview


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
