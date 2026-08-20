from io import BytesIO

from docx import Document
from openpyxl import load_workbook
from pptx import Presentation

from src.bdbu_agent.artifact_builder import build_artifact, infer_format, infer_formats
from src.bdbu_agent.office_toolchain import _render_text_diagnostics, render_preview


def test_generated_word_converts_markdown_and_latex_before_render_qa():
    content = (
        "# PDF 轉 Word\n"
        "**重要內容**：藥品 $A \\rightarrow B$。\n"
        "使用 \\text{BDBU} 並保留路徑 C:\\Users\\BDBU\\report.pdf。"
    )

    data, name, _mime = build_artifact(content, "Word 文件 (.docx)", "converted")
    document = Document(BytesIO(data))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)

    assert name == "converted.docx"
    assert "**" not in text
    assert "\\rightarrow" not in text
    assert "\\text" not in text
    assert "A → B" in text
    assert r"C:\Users\BDBU\report.pdf" in text
    assert any(run.bold and run.text == "重要內容" for run in document.paragraphs[1].runs)

    preview = render_preview(data, name)
    assert preview["status"] == "rendered"
    assert preview.get("warnings", []) == []


def test_render_text_diagnostics_does_not_treat_windows_paths_as_latex():
    warnings, issues = _render_text_diagnostics([
        r"來源位於 C:\Users\BDBU\report.pdf，網路路徑為 \\server\share。"
    ])
    assert warnings == []
    assert issues == []


def test_render_text_diagnostics_reports_syntax_as_warning_not_render_failure():
    warnings, issues = _render_text_diagnostics([
        r"**待確認** $A \rightarrow B$ 並使用 \text{BDBU}。"
    ])
    assert "unresolved Markdown bold markers" in warnings
    assert "unresolved LaTeX command text" in warnings
    assert "unresolved other LaTeX command text" in warnings
    assert issues == []


def test_format_routing_distinguishes_source_from_conversion_target_and_multiple_outputs():
    assert infer_format("把這份文件輸出成 PDF") == "PDF 文件 (.pdf)"
    assert infer_format("將 PDF 轉成 Word") == "Word 文件 (.docx)"
    assert infer_formats("請輸出 Word 與 PDF") == ["Word 文件 (.docx)", "PDF 文件 (.pdf)"]


def test_pptx_and_xlsx_do_not_silently_drop_long_or_narrative_content():
    long_lines = [f"第 {index} 個完整重點" for index in range(1, 26)]
    pptx_data, _name, _mime = build_artifact(
        "# 完整報告\n" + "\n".join(long_lines), "PowerPoint 簡報 (.pptx)", "report"
    )
    presentation = Presentation(BytesIO(pptx_data))
    rendered = "\n".join(shape.text for slide in presentation.slides for shape in slide.shapes if hasattr(shape, "text_frame"))
    assert len(presentation.slides) == 3
    assert all(line in rendered for line in long_lines)

    xlsx_data, _name, _mime = build_artifact(
        "報告前言不得遺失\n|欄位|內容|\n|---|---|\n|A|B|", "Excel 活頁簿 (.xlsx)", "report"
    )
    workbook = load_workbook(BytesIO(xlsx_data), data_only=False)
    assert "說明" in workbook.sheetnames
    assert workbook["說明"]["A1"].value == "報告前言不得遺失"
