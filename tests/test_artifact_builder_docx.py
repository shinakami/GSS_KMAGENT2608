from io import BytesIO

from docx import Document

from src.bdbu_agent.artifact_builder import build_artifact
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
