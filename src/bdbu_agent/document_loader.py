import csv
import hashlib
import json
import re
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from openpyxl import load_workbook
from pptx import Presentation
from pypdf import PdfReader
from charset_normalizer import from_bytes

from .input_preflight import validate_file_payload


SUPPORTED_TYPES = ["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "json"]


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
        pages = [page.extract_text() or "" for page in reader.pages]
        if pages and sum(len(page.strip()) for page in pages) < max(20, len(pages) * 5):
            raise ValueError("PDF 幾乎沒有文字層，可能是掃描影像；目前需要先執行 OCR")
        return "\n\n".join(f"[第 {index + 1} 頁]\n{text}" for index, text in enumerate(pages))
    if suffix == ".docx":
        doc = Document(BytesIO(data))
        lines = []
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph) and block.text.strip():
                lines.append(block.text)
            elif isinstance(block, Table):
                lines.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
        for section_index, section in enumerate(doc.sections):
            for label, part in (("頁首", section.header), ("頁尾", section.footer)):
                values = [paragraph.text for paragraph in part.paragraphs if paragraph.text.strip()]
                if values:
                    lines.append(f"[{label} {section_index + 1}] " + " ".join(values))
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
    match = from_bytes(data).best()
    decoded = str(match) if match is not None else data.decode("utf-8-sig", errors="strict")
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
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            boundary = max(text.rfind("\n", start, end), text.rfind("。", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        content = text[start:end].strip()
        if content:
            chunks.append({"source": source, "text": content})
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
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
