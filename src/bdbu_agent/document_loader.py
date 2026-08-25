import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import zipfile
from io import BytesIO, StringIO
from pathlib import Path
from xml.etree import ElementTree as ET

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
from charset_normalizer import from_bytes

from .input_preflight import validate_file_payload


SUPPORTED_TYPES = ["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "json"]
WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WORD_DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
OFFICE_MATH_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _find_local_tool(name: str, candidates: list[str]) -> str | None:
    discovered = shutil.which(name)
    return discovered or next((item for item in candidates if Path(item).is_file()), None)


def pdf_ocr_available() -> bool:
    tesseract = _find_local_tool("tesseract", [
        "C:/Program Files/Tesseract-OCR/tesseract.exe",
        "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
    ])
    pdftoppm = _find_local_tool("pdftoppm", [
        str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe"),
    ])
    return bool(tesseract and pdftoppm)


def _ocr_pdf(data: bytes, page_count: int) -> list[str]:
    if page_count > 100:
        raise ValueError("掃描 PDF 超過 100 頁 OCR 安全上限，請先拆分檔案")
    tesseract = _find_local_tool("tesseract", [
        "C:/Program Files/Tesseract-OCR/tesseract.exe",
        "C:/Program Files (x86)/Tesseract-OCR/tesseract.exe",
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
    ])
    pdftoppm = _find_local_tool("pdftoppm", [
        str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin/pdftoppm.exe"),
    ])
    if not tesseract or not pdftoppm:
        raise ValueError("PDF 沒有可用文字層，且本機尚未安裝 Tesseract OCR")
    with tempfile.TemporaryDirectory(prefix="bdbu_pdf_ocr_") as temp_name:
        temp = Path(temp_name)
        source = temp / "source.pdf"
        prefix = temp / "page"
        source.write_bytes(data)
        rendered = subprocess.run(
            [pdftoppm, "-png", "-r", "200", str(source), str(prefix)],
            capture_output=True, text=True, timeout=300,
        )
        images = sorted(temp.glob("page-*.png"))
        if rendered.returncode != 0 or not images:
            raise ValueError("PDF OCR 前置渲染失敗：" + (rendered.stderr or rendered.stdout))
        pages = []
        for image in images:
            completed = subprocess.run(
                [tesseract, str(image), "stdout", "-l", "chi_tra+eng"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            if completed.returncode != 0:
                completed = subprocess.run(
                    [tesseract, str(image), "stdout", "-l", "eng"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
                )
            if completed.returncode != 0:
                raise ValueError("Tesseract OCR 失敗：" + (completed.stderr or completed.stdout))
            pages.append(completed.stdout.strip())
        return pages


def _docx_supplementary_text(data: bytes) -> list[str]:
    """Read Word stories that python-docx does not expose through body paragraphs."""
    supplements: list[str] = []
    labels = {
        "word/footnotes.xml": "註腳",
        "word/endnotes.xml": "章末註",
        "word/comments.xml": "註解",
    }
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        for part_name, label in labels.items():
            if part_name not in archive.namelist():
                continue
            try:
                root = ET.fromstring(archive.read(part_name))
            except ET.ParseError:
                continue
            for paragraph in root.iter(f"{{{WORD_NS}}}p"):
                text = "".join(node.text or "" for node in paragraph.iter(f"{{{WORD_NS}}}t")).strip()
                if text:
                    supplements.append(f"[{label}] {text}")

        for part_name in archive.namelist():
            if not part_name.endswith(".xml") or not (
                part_name == "word/document.xml"
                or part_name.startswith("word/header")
                or part_name.startswith("word/footer")
            ):
                continue
            try:
                root = ET.fromstring(archive.read(part_name))
            except ET.ParseError:
                continue
            for textbox in root.iter(f"{{{WORD_NS}}}txbxContent"):
                text = " ".join(
                    node.text.strip() for node in textbox.iter(f"{{{WORD_NS}}}t")
                    if node.text and node.text.strip()
                )
                if text:
                    supplements.append(f"[文字方塊] {text}")
            for drawing in root.iter(f"{{{WORD_DRAWING_NS}}}docPr"):
                alt = (drawing.get("descr") or drawing.get("title") or "").strip()
                if alt:
                    supplements.append(f"[圖片替代文字] {alt}")
            for math_node in root.iter(f"{{{OFFICE_MATH_NS}}}oMath"):
                text = "".join(
                    node.text or "" for node in math_node.iter(f"{{{OFFICE_MATH_NS}}}t")
                ).strip()
                if text:
                    supplements.append(f"[公式] {text}")
    return list(dict.fromkeys(supplements))


def safe_filename(name: str) -> str:
    name = Path(name).name
    return re.sub(r"[^\w.()\-\u4e00-\u9fff]", "_", name)


def save_uploaded_file(uploaded_file, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    data = uploaded_file.getvalue()
    validate_file_payload(uploaded_file.name, data)
    digest = hashlib.sha256(data).hexdigest()[:10]
    original = safe_filename(uploaded_file.name)
    target = folder / f"{Path(original).stem}_{digest}{Path(original).suffix.lower()}"
    if not target.exists():
        target.write_bytes(data)
    return target


def extract_text_from_bytes(name: str, data: bytes) -> str:
    validate_file_payload(name, data)
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF 已加密，需要先解除密碼保護")
        if len(reader.pages) > 500:
            raise ValueError(f"PDF 共 {len(reader.pages)} 頁，超過 500 頁安全上限")
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text(extraction_mode="layout") or "")
            except (TypeError, ValueError):
                pages.append(page.extract_text() or "")
        if pages and sum(len(page.strip()) for page in pages) < max(20, len(pages) * 5):
            pages = _ocr_pdf(data, len(reader.pages))
        return "\n\n".join(f"[第 {index + 1} 頁]\n{text}" for index, text in enumerate(pages))
    if suffix == ".docx":
        doc = Document(BytesIO(data))
        lines = []
        table_index = 0
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph) and block.text.strip():
                style_name = str(getattr(getattr(block, "style", None), "name", "") or "")
                if style_name.casefold().startswith(("heading", "標題")):
                    lines.append(f"[章節：{block.text.strip()}]")
                lines.append(block.text)
            elif isinstance(block, Table):
                table_index += 1
                lines.append(f"[表格 {table_index}]")
                lines.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
        for section_index, section in enumerate(doc.sections):
            for label, part in (("頁首", section.header), ("頁尾", section.footer)):
                values = [paragraph.text for paragraph in part.paragraphs if paragraph.text.strip()]
                if values:
                    lines.append(f"[{label} {section_index + 1}] " + " ".join(values))
        lines.extend(_docx_supplementary_text(data))
        return "\n".join(lines)
    if suffix == ".pptx":
        presentation = Presentation(BytesIO(data))
        if len(presentation.slides) > 300:
            raise ValueError(f"PPTX 共 {len(presentation.slides)} 張，超過 300 張安全上限")
        lines = []
        for slide_index, slide in enumerate(presentation.slides):
            lines.append(f"[投影片 {slide_index + 1}]")
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text.strip():
                    lines.append(shape.text)
                if getattr(shape, "has_table", False):
                    lines.append(f"[投影片 {slide_index + 1} 表格]")
                    lines.extend("\t".join(cell.text for cell in row.cells) for row in shape.table.rows)
        return "\n".join(lines)
    if suffix == ".xlsx":
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=False)
        lines = []
        cell_count = 0
        for sheet in workbook.worksheets:
            lines.append(f"[工作表：{sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                cell_count += len(row)
                if cell_count > 500_000:
                    raise ValueError("XLSX 超過 500,000 個儲存格安全上限")
                lines.append("\t".join("" if value is None else str(value) for value in row))
        return "\n".join(lines)
    # UTF-8 is the dominant format for knowledge text.  Short CJK documents can
    # be misidentified by statistical detectors, which previously made their
    # indexed text impossible to find.  Only use detection after strict UTF-8.
    try:
        decoded = data.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError:
        match = from_bytes(data).best()
        decoded = str(match) if match is not None else data.decode("utf-8", errors="replace")
    if suffix == ".json":
        try:
            return json.dumps(json.loads(decoded), ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            return decoded
    if suffix == ".csv":
        return "\n".join("\t".join(row) for row in csv.reader(StringIO(decoded)))
    return decoded


def extract_text(path: Path) -> str:
    return extract_text_from_bytes(path.name, path.read_bytes())


def make_chunks(text: str, source: str, chunk_size: int = 1800, overlap: int = 250) -> list[dict]:
    """Split on document structure first, falling back to bounded text windows."""
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []

    structural_marker = re.compile(
        r"^\[(?:章節：|第\s*\d+\s*頁|投影片\s*\d+|工作表：|表格\s*\d+)",
        re.IGNORECASE,
    )
    blocks: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if structural_marker.match(stripped) and current:
            blocks.append("\n".join(current).strip())
            current = []
        if stripped:
            current.append(stripped)
        elif current:
            blocks.append("\n".join(current).strip())
            current = []
    if current:
        blocks.append("\n".join(current).strip())

    def split_long(value: str) -> list[str]:
        parts: list[str] = []
        start = 0
        while start < len(value):
            end = min(len(value), start + chunk_size)
            if end < len(value):
                boundary = max(value.rfind("\n", start, end), value.rfind("。", start, end))
                if boundary > start + chunk_size // 2:
                    end = boundary + 1
            part = value[start:end].strip()
            if part:
                parts.append(part)
            if end >= len(value):
                break
            start = max(start + 1, end - overlap)
        return parts

    chunks: list[dict] = []
    pending: list[str] = []
    pending_size = 0
    for block in blocks:
        if len(block) > chunk_size:
            if pending:
                chunks.append({"source": source, "text": "\n\n".join(pending)})
                pending, pending_size = [], 0
            chunks.extend({"source": source, "text": part} for part in split_long(block))
            continue
        separator = 2 if pending else 0
        if pending and pending_size + separator + len(block) > chunk_size:
            chunks.append({"source": source, "text": "\n\n".join(pending)})
            carry = pending[-1] if len(pending[-1]) <= overlap else ""
            pending = [carry] if carry else []
            pending_size = len(carry)
        pending.append(block)
        pending_size += (2 if len(pending) > 1 else 0) + len(block)
    if pending:
        chunks.append({"source": source, "text": "\n\n".join(pending)})
    return chunks


def _terms(text: str) -> set[str]:
    lowered = text.lower()
    latin = set(re.findall(r"[a-z0-9_\-]{2,}", lowered))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    chinese = {run[i : i + 2] for run in chinese_runs for i in range(max(0, len(run) - 1))}
    return latin | chinese


def retrieve(chunks: list[dict], query: str, top_k: int = 12, max_chars: int = 60000) -> list[dict]:
    query_terms = _terms(query)
    scored = []
    for index, chunk in enumerate(chunks):
        terms = _terms(chunk["text"])
        score = len(query_terms & terms) / max(1, len(query_terms))
        scored.append((score, -index, chunk))
    scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
    selected, total = [], 0
    for _, _, chunk in scored[:top_k]:
        if total + len(chunk["text"]) > max_chars:
            continue
        selected.append(chunk)
        total += len(chunk["text"])
    return selected
