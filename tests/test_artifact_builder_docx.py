from io import BytesIO

from docx import Document
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
import pytest

from src.bdbu_agent import artifact_builder
from src.bdbu_agent.artifact_builder import build_artifact, infer_format, infer_formats, wants_artifact
from src.bdbu_agent.office_toolchain import _render_text_diagnostics, render_preview


@pytest.mark.office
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


def test_summary_to_pdf_wording_is_recognized_as_artifact_request():
    prompt = "請幫我整理需求訪談會議紀錄以及專案工作計畫書，並總結成一份PDF"

    assert wants_artifact(prompt) is True
    assert infer_format(prompt) == "PDF 文件 (.pdf)"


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


def test_generic_docx_materializes_markdown_table_as_word_table():
    data, _name, _mime = build_artifact(
        "# 清單\n|欄位|說明|\n|---|---|\n|A|完整內容|",
        "Word 文件 (.docx)",
        "table-report",
    )
    document = Document(BytesIO(data))

    assert len(document.tables) == 1
    assert [cell.text for cell in document.tables[0].rows[0].cells] == ["欄位", "說明"]
    assert [cell.text for cell in document.tables[0].rows[1].cells] == ["A", "完整內容"]
    assert all(run.bold for cell in document.tables[0].rows[0].cells for run in cell.paragraphs[0].runs)


def test_generic_docx_has_formal_bdbu_page_and_typography_defaults():
    data, _name, _mime = build_artifact(
        "# 正式報告\n## 執行摘要\n完整內容",
        "Word 文件 (.docx)",
        "formal-report",
    )
    document = Document(BytesIO(data))
    normal = document.styles["Normal"]
    footer_xml = document.sections[0].footer._element.xml

    assert normal.font.name == "Microsoft JhengHei"
    assert 2.0 <= document.sections[0].top_margin.cm <= 2.4
    assert "PAGE" in footer_xml
    assert document.core_properties.author == "BDBU AI 助理"
    assert document.paragraphs[0].style.name == "Heading 1"
    assert document.paragraphs[1].style.name == "Heading 2"


def test_generic_pdf_has_metadata_hierarchy_and_page_footer():
    body = "\n".join(["# BDBU 正式報告", "## 執行摘要", *(f"第 {index} 項完整內容" for index in range(120))])
    data, _name, _mime = build_artifact(body, "PDF 文件 (.pdf)", "formal-report")
    reader = PdfReader(BytesIO(data))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)

    assert len(reader.pages) >= 2
    assert reader.metadata.author == "BDBU AI 助理"
    assert reader.metadata.title == "BDBU 正式報告"
    assert "第 1 頁" in extracted
    assert "第 119 項完整內容" in extracted


def test_pdf_ttf_failure_uses_validated_cjk_font_not_helvetica(monkeypatch):
    monkeypatch.setattr(artifact_builder, "_font_path", lambda: "broken-cjk.ttf")
    monkeypatch.setattr(
        artifact_builder,
        "TTFont",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("broken TTC")),
    )

    data, name, mime = build_artifact(
        "藥品供應智慧監測 BDBU", "PDF 文件 (.pdf)", "cjk-report"
    )
    extracted = PdfReader(BytesIO(data)).pages[0].extract_text() or ""

    assert name == "cjk-report.pdf"
    assert mime == "application/pdf"
    assert "藥品供應智慧監測" in extracted


def test_pdf_fails_closed_when_no_cjk_font_can_be_registered(monkeypatch):
    monkeypatch.setattr(artifact_builder, "_font_path", lambda: "broken-cjk.ttf")
    monkeypatch.setattr(
        artifact_builder,
        "TTFont",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("broken TTC")),
    )
    monkeypatch.setattr(
        artifact_builder,
        "UnicodeCIDFont",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("CID unavailable")),
    )

    with pytest.raises(RuntimeError, match="找不到可安全產生中文 PDF 的 CJK 字型"):
        build_artifact("中文內容", "PDF 文件 (.pdf)", "must-fail")
