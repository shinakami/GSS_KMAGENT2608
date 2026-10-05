"""Basic generation and reopen checks, not pixel-level layout acceptance."""
from io import BytesIO
import json
import zipfile

import pytest
from src.bdbu_agent.artifact_builder import FORMAT_INFO, build_artifact


@pytest.mark.parametrize("label", list(FORMAT_INFO))
def test_every_advertised_artifact_format_can_be_reopened(label):
    from docx import Document
    from openpyxl import load_workbook
    from pptx import Presentation
    from pypdf import PdfReader
    from PIL import Image

    text = "# BDBU smoke\n繁體中文測試\n每日缺貨告警\n|ID|需求|\n|---|---|\n|A1|通知|"
    data, name, mime = build_artifact(text, label, "smoke")
    ext = FORMAT_INFO[label][0]
    assert data and mime and name == f"smoke.{ext}"
    stream = BytesIO(data)
    if ext == "docx":
        assert any("BDBU" in p.text for p in Document(stream).paragraphs)
    elif ext == "pdf":
        pdf = PdfReader(stream)
        assert pdf.pages and "BDBU" in ''.join(p.extract_text() or '' for p in pdf.pages)
    elif ext == "xlsx":
        book = load_workbook(stream)
        assert book.sheetnames
        book.close()
    elif ext == "pptx":
        assert len(Presentation(stream).slides) > 0
    elif ext == "png":
        image = Image.open(stream)
        assert image.format == "PNG"
        image.verify()
    elif ext == "zip":
        with zipfile.ZipFile(stream) as archive:
            assert archive.testzip() is None
            assert set(archive.namelist()) == {'smoke.md', 'smoke.docx', 'smoke.pdf'}
            assert PdfReader(BytesIO(archive.read('smoke.pdf'))).pages
            Document(BytesIO(archive.read('smoke.docx')))
    elif ext == "json":
        assert "每日缺貨告警" in json.loads(data)['content']
    else:
        assert data.decode('utf-8-sig').strip()
