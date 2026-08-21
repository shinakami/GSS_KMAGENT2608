from io import BytesIO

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
