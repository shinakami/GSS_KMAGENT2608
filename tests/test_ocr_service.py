from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw

from src.bdbu_agent import ocr_service


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


def test_ocr_status_requires_requested_language_packs(monkeypatch):
    monkeypatch.setenv("BDBU_PDF_OCR_LANGUAGES", "chi_tra+eng")
    monkeypatch.setattr(
        ocr_service,
        "_resolve_tool",
        lambda name, *_args: f"/tools/{name}",
    )

    def fake_run(command, **_kwargs):
        if "--version" in command:
            return _completed("tesseract 5.5.0\n")
        if "--list-langs" in command:
            return _completed("List of available languages in tessdata (1):\neng\n")
        raise AssertionError(command)

    monkeypatch.setattr(ocr_service, "_run_tool", fake_run)
    ocr_service.clear_pdf_ocr_status_cache()

    status = ocr_service.pdf_ocr_status()

    assert status["available"] is False
    assert status["missing_languages"] == ["chi_tra"]
    assert any(item["code"] == "ocr_languages_missing" for item in status["issues"])


def test_ocr_status_reports_complete_runtime(monkeypatch):
    monkeypatch.setenv("BDBU_PDF_OCR_LANGUAGES", "chi_tra+eng")
    monkeypatch.setattr(
        ocr_service,
        "_resolve_tool",
        lambda name, *_args: f"/tools/{name}",
    )

    def fake_run(command, **_kwargs):
        if "--version" in command:
            return _completed("tesseract 5.5.0\n")
        if "--list-langs" in command:
            return _completed(
                "List of available languages in tessdata (3):\nchi_tra\neng\nosd\n"
            )
        raise AssertionError(command)

    monkeypatch.setattr(ocr_service, "_run_tool", fake_run)
    ocr_service.clear_pdf_ocr_status_cache()

    status = ocr_service.pdf_ocr_status()

    assert status["available"] is True
    assert status["languages"] == "chi_tra+eng"
    assert status["dpi"] == 300
    assert status["missing_languages"] == []


def test_ocr_quality_gate_rejects_empty_or_garbled_text():
    assert ocr_service.assess_ocr_text("??? \ufffd\ufffd")['status'] == "failed"
    assert ocr_service.assess_ocr_text(
        "藥品供應智慧監測系統需求訪談會議紀錄"
    )['status'] != "failed"


def test_ocr_preprocessing_writes_clean_grayscale_png(tmp_path: Path):
    source = tmp_path / "source.png"
    target = tmp_path / "prepared.png"
    image = Image.new("RGB", (800, 500), "white")
    draw = ImageDraw.Draw(image)
    for offset in range(80, 420, 55):
        draw.line((80, offset, 720, offset), fill="black", width=4)
    image.rotate(1.5, expand=True, fillcolor="white").save(source)

    audit = ocr_service.preprocess_ocr_image(source, target)

    assert target.is_file()
    with Image.open(target) as prepared:
        assert prepared.mode == "L"
        assert prepared.width > 0 and prepared.height > 0
    assert -3.0 <= audit["deskew_angle"] <= 3.0
