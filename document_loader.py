import csv
import hashlib
import json
import re
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader


SUPPORTED_TYPES = ["pdf", "docx", "xlsx", "csv", "txt", "md", "json"]


def safe_filename(name: str) -> str:
    name = Path(name).name
    return re.sub(r"[^\w.()\-\u4e00-\u9fff]", "_", name)


def save_uploaded_file(uploaded_file, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    data = uploaded_file.getvalue()
    digest = hashlib.sha256(data).hexdigest()[:10]
    original = safe_filename(uploaded_file.name)
    target = folder / f"{Path(original).stem}_{digest}{Path(original).suffix.lower()}"
    if not target.exists():
        target.write_bytes(data)
    return target


def extract_text_from_bytes(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)
    if suffix == ".docx":
        doc = Document(BytesIO(data))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        tables = ["\t".join(cell.text for cell in row.cells) for table in doc.tables for row in table.rows]
        return "\n".join(paragraphs + tables)
    if suffix == ".xlsx":
        workbook = load_workbook(BytesIO(data), read_only=True, data_only=True)
        lines = []
        for sheet in workbook.worksheets:
            lines.append(f"[工作表：{sheet.title}]")
            for row in sheet.iter_rows(values_only=True):
                lines.append("\t".join("" if value is None else str(value) for value in row))
        return "\n".join(lines)
    decoded = data.decode("utf-8-sig", errors="replace")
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

