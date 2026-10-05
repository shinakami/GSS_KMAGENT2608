"""Optional installed-engine check with an isolated synthetic scanned PDF."""
from io import BytesIO
from pathlib import Path
import pytest


@pytest.mark.office
def test_installed_ocr_reads_scanned_bilingual_pdf():
    from PIL import Image, ImageDraw, ImageFont
    from src.bdbu_agent.ocr_service import pdf_ocr_status, ocr_pdf_pages
    status = pdf_ocr_status(refresh=True)
    if not status['available']:
        pytest.skip('Tesseract with chi_tra+eng is required')
    font_path = Path('C:/Windows/Fonts/msjh.ttc')
    if not font_path.is_file():
        pytest.skip('Chinese fixture font not available on this host')
    image = Image.new('RGB', (1800, 900), 'white')
    draw = ImageDraw.Draw(image)
    draw.text((100, 180), 'BDBU 2026', font=ImageFont.truetype(str(font_path), 72), fill='black')
    draw.text((100, 350), '每日缺貨告警', font=ImageFont.truetype(str(font_path), 72), fill='black')
    output = BytesIO()
    image.save(output, format='PDF', resolution=150)
    text = ''.join(ocr_pdf_pages(output.getvalue(), 1)).replace(' ', '').replace('\n', '')
    assert 'BDBU' in text and '2026' in text
    assert '每日缺貨告警' in text
