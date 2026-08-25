from io import BytesIO
import zipfile

from docx import Document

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
