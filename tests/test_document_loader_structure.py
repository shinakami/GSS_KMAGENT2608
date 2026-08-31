from io import BytesIO
import zipfile

import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches

from src.bdbu_agent import document_loader
from src.bdbu_agent.document_loader import extract_text_from_bytes, make_chunks


def test_docx_extraction_preserves_heading_and_table_locators():
    document = Document()
    document.add_heading("系統安全設計", level=1)
    document.add_paragraph("系統必須保留稽核紀錄。")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "欄位"
    table.cell(0, 1).text = "說明"
    table.cell(1, 0).text = "角色"
    table.cell(1, 1).text = "權限"
    stream = BytesIO()
    document.save(stream)

    extracted = extract_text_from_bytes("spec.docx", stream.getvalue())
    chunks = make_chunks(extracted, "spec.docx", chunk_size=120)

    assert "[章節：系統安全設計]" in extracted
    assert "[表格 1]" in extracted
    assert any("系統安全設計" in item["text"] for item in chunks)
    assert any("角色" in item["text"] and "權限" in item["text"] for item in chunks)


def test_short_utf8_cjk_text_is_not_misdetected():
    extracted = extract_text_from_bytes("short.txt", "藥品缺貨預警".encode("utf-8"))
    assert extracted == "藥品缺貨預警"


def test_docx_extraction_includes_supplementary_word_stories():
    document = Document()
    document.add_paragraph("本文")
    source = BytesIO()
    document.save(source)
    enriched = BytesIO()
    comments = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:comments xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:comment w:id="0"><w:p><w:r><w:t>審查者補充內容</w:t></w:r></w:p></w:comment>'
        '</w:comments>'
    ).encode("utf-8")
    with zipfile.ZipFile(BytesIO(source.getvalue()), "r") as archive_in:
        with zipfile.ZipFile(enriched, "w", zipfile.ZIP_DEFLATED) as archive_out:
            for item in archive_in.infolist():
                archive_out.writestr(item, archive_in.read(item.filename))
            archive_out.writestr("word/comments.xml", comments)

    extracted = extract_text_from_bytes("review.docx", enriched.getvalue())

    assert "本文" in extracted
    assert "[註解] 審查者補充內容" in extracted


def _block_sdt(text: str, tag: str):
    sdt = OxmlElement("w:sdt")
    properties = OxmlElement("w:sdtPr")
    marker = OxmlElement("w:tag")
    marker.set(qn("w:val"), tag)
    properties.append(marker)
    content = OxmlElement("w:sdtContent")
    paragraph = OxmlElement("w:p")
    run = OxmlElement("w:r")
    node = OxmlElement("w:t")
    node.text = text
    run.append(node)
    paragraph.append(run)
    content.append(paragraph)
    sdt.extend([properties, content])
    return sdt, content


def test_docx_ooxml_fallback_reads_block_sdt_and_deduplicates_occurrences():
    document = Document()
    document.add_paragraph("一般本文")
    sdt, content = _block_sdt("內容控制項專屬文字", "BDBU_SECTION:controlled")
    controlled_table = document.add_table(rows=2, cols=2)
    controlled_table.cell(0, 0).text = "受控欄位"
    controlled_table.cell(0, 1).text = "受控說明"
    controlled_table.cell(1, 0).text = "受控值"
    controlled_table.cell(1, 1).text = "完整保留"
    content.append(controlled_table._tbl)
    body = document._element.body
    body.insert(len(body) - 1, sdt)
    stream = BytesIO()
    document.save(stream)

    extracted = extract_text_from_bytes("controlled.docx", stream.getvalue())

    assert "[內容控制項：BDBU_SECTION:controlled]" in extracted
    assert extracted.count("內容控制項專屬文字") == 1
    assert extracted.count("受控欄位\t受控說明") == 1
    assert extracted.count("受控值\t完整保留") == 1


def test_docx_ooxml_fallback_reads_non_sdt_wrapped_body_paragraphs_once():
    document = Document()
    document.add_paragraph("合法重複文字")
    wrapper = OxmlElement("w:customXml")
    for text in ("被包裝的主文段落", "合法重複文字"):
        paragraph = OxmlElement("w:p")
        run = OxmlElement("w:r")
        node = OxmlElement("w:t")
        node.text = text
        run.append(node)
        paragraph.append(run)
        wrapper.append(paragraph)
    document._element.body.insert(len(document._element.body) - 1, wrapper)
    stream = BytesIO()
    document.save(stream)

    extracted = extract_text_from_bytes("wrapped-body.docx", stream.getvalue())

    assert extracted.count("被包裝的主文段落") == 1
    # One direct paragraph and one independently visible wrapped occurrence.
    assert extracted.count("合法重複文字") == 2
    assert "[OOXML 主文段落" in extracted


def test_docx_ooxml_fallback_reads_header_footer_tables_and_block_sdts():
    document = Document()
    document.add_paragraph("本文")
    header = document.sections[0].header
    header_table = header.add_table(rows=2, cols=2, width=Inches(6))
    header_table.cell(0, 0).text = "文件編號"
    header_table.cell(0, 1).text = "版本"
    header_table.cell(1, 0).text = "CP4111F03"
    header_table.cell(1, 1).text = "5.1"
    header_sdt, _content = _block_sdt("頁首受控文字", "header-control")
    header._element.append(header_sdt)
    footer = document.sections[0].footer
    footer_table = footer.add_table(rows=1, cols=2, width=Inches(6))
    footer_table.cell(0, 0).text = "BDBU"
    footer_table.cell(0, 1).text = "機密"
    stream = BytesIO()
    document.save(stream)

    extracted = extract_text_from_bytes("header-tables.docx", stream.getvalue())

    assert "[頁首內容控制項" in extracted
    assert extracted.count("頁首受控文字") == 1
    assert "[頁首表格" in extracted
    assert "文件編號\t版本" in extracted
    assert "CP4111F03\t5.1" in extracted
    assert "[頁尾表格" in extracted
    assert "BDBU\t機密" in extracted


def test_chunking_preserves_tab_delimited_cell_boundaries():
    chunks = make_chunks("[表格 1]\n欄位 A\t欄位 B\n值 A\t值 B", "table.docx")
    joined = "\n".join(item["text"] for item in chunks)
    assert "欄位 A\t欄位 B" in joined
    assert "值 A\t值 B" in joined


def test_office_zip_preflight_rejects_missing_main_part():
    invalid = BytesIO()
    with zipfile.ZipFile(invalid, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
    with pytest.raises(ValueError, match="word/document.xml"):
        extract_text_from_bytes("broken.docx", invalid.getvalue())


def test_mixed_pdf_ocr_runs_only_for_pages_with_insufficient_text(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self, **_kwargs):
            return self.text

    class FakeReader:
        is_encrypted = False

        def __init__(self, _stream):
            self.pages = [FakePage("Page one has a usable text layer."), FakePage("")]

    calls = []
    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)
    monkeypatch.setattr(document_loader, "pdf_ocr_available", lambda: True)
    monkeypatch.setattr(
        document_loader,
        "_ocr_pdf",
        lambda _data, page_count, page_numbers=None: calls.append((page_count, page_numbers)) or ["OCR page two"],
    )

    extracted = extract_text_from_bytes("mixed.pdf", b"%PDF-1.7\nmock")

    assert calls == [(2, [2])]
    assert "Page one has a usable text layer." in extracted
    assert "OCR page two" in extracted


def test_pure_scanned_pdf_without_ocr_is_rejected_before_indexing(monkeypatch):
    class FakePage:
        def extract_text(self, **_kwargs):
            return ""

    class FakeReader:
        is_encrypted = False

        def __init__(self, _stream):
            self.pages = [FakePage(), FakePage()]

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)
    monkeypatch.setattr(document_loader, "pdf_ocr_available", lambda: False)
    monkeypatch.setattr(
        document_loader,
        "pdf_ocr_status",
        lambda: {"message": "缺少 Tesseract 與 chi_tra 語言包"},
    )

    with pytest.raises(ValueError, match="所有頁面.*無法安全納入知識庫"):
        extract_text_from_bytes("scan.pdf", b"%PDF-1.7\nmock")


def test_mixed_pdf_diagnostic_markers_are_not_indexed(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self, **_kwargs):
            return self.text

    class FakeReader:
        is_encrypted = False

        def __init__(self, _stream):
            self.pages = [FakePage("這是可正常索引的第一頁文字內容。"), FakePage("")]

    monkeypatch.setattr(document_loader, "PdfReader", FakeReader)
    monkeypatch.setattr(document_loader, "pdf_ocr_available", lambda: False)

    extracted = extract_text_from_bytes("mixed.pdf", b"%PDF-1.7\nmock")
    chunks = make_chunks(extracted, "mixed.pdf")
    indexed = "\n".join(item["text"] for item in chunks)

    assert "可正常索引" in indexed
    assert "本機 OCR 不可用" not in indexed
