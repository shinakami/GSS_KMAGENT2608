import csv
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from collections import Counter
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
MAX_OFFICE_ZIP_ENTRIES = 20_000
MAX_OFFICE_EXPANDED_BYTES = 512 * 1024 * 1024
MAX_OFFICE_COMPRESSION_RATIO = 500
_OFFICE_REQUIRED_PART = {
    ".docx": "word/document.xml",
    ".pptx": "ppt/presentation.xml",
    ".xlsx": "xl/workbook.xml",
}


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


def _preflight_office_zip(name: str, data: bytes) -> dict:
    """Reject malformed, encrypted and expansion-bomb Office packages early."""
    suffix = Path(name).suffix.lower()
    required_part = _OFFICE_REQUIRED_PART.get(suffix)
    try:
        archive_context = zipfile.ZipFile(BytesIO(data), "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"{Path(name).name} 不是有效的 Office ZIP 套件：{exc}") from exc
    with archive_context as archive:
        entries = archive.infolist()
        if len(entries) > MAX_OFFICE_ZIP_ENTRIES:
            raise ValueError(
                f"{Path(name).name} 含 {len(entries):,} 個 ZIP 元件，超過安全上限 "
                f"{MAX_OFFICE_ZIP_ENTRIES:,}"
            )
        names: set[str] = set()
        expanded = 0
        compressed = 0
        for item in entries:
            normalized = item.filename.replace("\\", "/")
            parts = [part for part in normalized.split("/") if part]
            if normalized.startswith("/") or ".." in parts:
                raise ValueError(f"{Path(name).name} 含不安全的 ZIP 路徑：{item.filename}")
            if item.flag_bits & 0x1:
                raise ValueError(f"{Path(name).name} 含加密的 Office 元件，無法安全解析")
            if normalized in names:
                raise ValueError(f"{Path(name).name} 含重複的 Office 元件：{normalized}")
            names.add(normalized)
            expanded += max(0, int(item.file_size))
            compressed += max(0, int(item.compress_size))
        if expanded > MAX_OFFICE_EXPANDED_BYTES:
            raise ValueError(
                f"{Path(name).name} 解壓後約 {expanded / 1024 / 1024:.1f} MB，"
                f"超過 {MAX_OFFICE_EXPANDED_BYTES / 1024 / 1024:.0f} MB 安全上限"
            )
        ratio = expanded / max(1, compressed)
        if expanded > 1024 * 1024 and ratio > MAX_OFFICE_COMPRESSION_RATIO:
            raise ValueError(
                f"{Path(name).name} 的 Office ZIP 壓縮比 {ratio:.1f}:1 異常，已拒絕解析"
            )
        required_parts = {"[Content_Types].xml", "_rels/.rels"}
        if required_part:
            required_parts.add(required_part)
        missing_parts = sorted(required_parts - names)
        if missing_parts:
            raise ValueError(
                f"{Path(name).name} 缺少必要 Office 元件：{'、'.join(missing_parts)}"
            )
        corrupt = archive.testzip()
        if corrupt:
            raise ValueError(f"{Path(name).name} 的 Office ZIP CRC 錯誤：{corrupt}")
    return {
        "entries": len(entries),
        "expanded_bytes": expanded,
        "compressed_bytes": compressed,
        "compression_ratio": round(ratio, 2),
    }


def _ocr_pdf(
    data: bytes,
    page_count: int,
    page_numbers: list[int] | None = None,
) -> list[str]:
    requested_pages = list(page_numbers or range(1, page_count + 1))
    if len(requested_pages) > 100:
        raise ValueError("掃描 PDF 超過 100 頁 OCR 安全上限，請先拆分檔案")
    if any(page < 1 or page > page_count for page in requested_pages):
        raise ValueError("PDF OCR 頁碼超出文件範圍")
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
        source.write_bytes(data)
        pages = []
        for page_number in requested_pages:
            prefix = temp / f"page-{page_number}"
            rendered = subprocess.run(
                [
                    pdftoppm, "-png", "-r", "200", "-f", str(page_number),
                    "-l", str(page_number), "-singlefile", str(source), str(prefix),
                ],
                capture_output=True, text=True, timeout=120,
            )
            image = prefix.with_suffix(".png")
            if rendered.returncode != 0 or not image.is_file():
                raise ValueError("PDF OCR 前置渲染失敗：" + (rendered.stderr or rendered.stdout))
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


def _word_paragraph_text(paragraph: ET.Element) -> str:
    values: list[str] = []
    for node in paragraph.iter():
        if node.tag == f"{{{WORD_NS}}}t" and node.text:
            values.append(node.text)
        elif node.tag == f"{{{WORD_NS}}}tab":
            values.append("\t")
        elif node.tag in {f"{{{WORD_NS}}}br", f"{{{WORD_NS}}}cr"}:
            values.append("\n")
    return "".join(values).strip()


def _cell_paragraphs_without_nested_tables(cell: ET.Element) -> list[ET.Element]:
    paragraphs: list[ET.Element] = []

    def visit(node: ET.Element) -> None:
        for child in node:
            if child.tag == f"{{{WORD_NS}}}tbl":
                continue
            if child.tag == f"{{{WORD_NS}}}p":
                paragraphs.append(child)
            else:
                visit(child)

    visit(cell)
    return paragraphs


def _word_table_rows(table: ET.Element) -> list[str]:
    rows: list[str] = []
    for row in table.findall(f"{{{WORD_NS}}}tr"):
        cells: list[str] = []
        for cell in row.findall(f"{{{WORD_NS}}}tc"):
            paragraphs = [
                _word_paragraph_text(paragraph)
                for paragraph in _cell_paragraphs_without_nested_tables(cell)
            ]
            cells.append("\n".join(value for value in paragraphs if value))
        value = "\t".join(cells).rstrip()
        if value:
            rows.append(value)
    return rows


def _top_level_block_sdts(root: ET.Element) -> list[ET.Element]:
    output: list[ET.Element] = []

    def visit(node: ET.Element, *, inside_table: bool = False, covered: bool = False) -> None:
        for child in node:
            if child.tag == f"{{{WORD_NS}}}tbl":
                visit(child, inside_table=True, covered=covered)
            elif child.tag == f"{{{WORD_NS}}}sdt":
                selected = not inside_table and not covered
                if selected:
                    output.append(child)
                visit(child, inside_table=inside_table, covered=covered or selected)
            else:
                visit(child, inside_table=inside_table, covered=covered)

    visit(root)
    return output


def _sdt_text_blocks(sdt: ET.Element, *, include_tables: bool) -> list[str]:
    content = sdt.find(f"{{{WORD_NS}}}sdtContent")
    if content is None:
        return []
    blocks: list[str] = []

    def visit(node: ET.Element) -> None:
        for child in node:
            if child.tag == f"{{{WORD_NS}}}p":
                value = _word_paragraph_text(child)
                if value:
                    blocks.append(value)
            elif child.tag == f"{{{WORD_NS}}}tbl":
                if include_tables:
                    blocks.extend(_word_table_rows(child))
                    for nested in child.iter(f"{{{WORD_NS}}}tbl"):
                        if nested is not child:
                            blocks.extend(_word_table_rows(nested))
            else:
                visit(child)

    visit(content)
    return blocks


def _sdt_name(sdt: ET.Element, fallback: str) -> str:
    properties = sdt.find(f"{{{WORD_NS}}}sdtPr")
    if properties is not None:
        for tag_name in ("tag", "alias"):
            marker = properties.find(f"{{{WORD_NS}}}{tag_name}")
            value = "" if marker is None else marker.get(f"{{{WORD_NS}}}val", "").strip()
            if value:
                return value
    return fallback


def _body_ooxml_fallback_groups(root: ET.Element) -> list[tuple[str, list[str]]]:
    """Return every visible body paragraph/table not owned by a block SDT.

    ``python-docx.iter_inner_content`` only exposes direct body children. Word
    may legally wrap visible blocks in ``customXml``, revision and other OOXML
    containers. Block SDTs are handled separately so their useful locator label
    is retained; everything else is traversed in document order. Paragraphs in
    table cells are represented by their row value and are not emitted twice.
    """
    groups: list[tuple[str, list[str]]] = []
    paragraph_index = 0
    table_index = 0

    def visit(node: ET.Element, *, inside_table: bool = False) -> None:
        nonlocal paragraph_index, table_index
        for child in node:
            if child.tag == f"{{{WORD_NS}}}sdt" and not inside_table:
                # _top_level_block_sdts/_sdt_text_blocks preserve its identity.
                continue
            if child.tag == f"{{{WORD_NS}}}p":
                if not inside_table:
                    paragraph_index += 1
                    value = _word_paragraph_text(child)
                    if value:
                        groups.append((f"[OOXML 主文段落 {paragraph_index}]", [value]))
                continue
            if child.tag == f"{{{WORD_NS}}}tbl":
                table_index += 1
                values = _word_table_rows(child)
                if values:
                    groups.append((f"[OOXML 主文表格 {table_index}]", values))
                # Discover nested tables. Their paragraphs were intentionally
                # excluded from the outer row strings.
                visit(child, inside_table=True)
                continue
            visit(child, inside_table=inside_table)

    body = root.find(f"{{{WORD_NS}}}body")
    if body is not None:
        visit(body)
    return groups


def _docx_ooxml_fallback_text(data: bytes, baseline_texts: list[str]) -> list[str]:
    """Supplement python-docx with all OOXML body blocks and Word stories.

    The count-based de-duplication consumes only occurrences already emitted by
    python-docx.  Repeated legal values in separate controls/tables therefore
    remain repeated instead of being globally collapsed.
    """
    remaining = Counter(
        re.sub(r"\s+", " ", str(value)).strip()
        for value in baseline_texts if str(value).strip()
    )
    groups: list[tuple[str, list[str]]] = []
    with zipfile.ZipFile(BytesIO(data), "r") as archive:
        body_root = ET.fromstring(archive.read("word/document.xml"))
        groups.extend(_body_ooxml_fallback_groups(body_root))
        for index, sdt in enumerate(_top_level_block_sdts(body_root), 1):
            groups.append((
                f"[內容控制項：{_sdt_name(sdt, str(index))}]",
                _sdt_text_blocks(sdt, include_tables=True),
            ))

        for part_name in sorted(archive.namelist()):
            match = re.fullmatch(r"word/(header|footer)(\d*)\.xml", part_name)
            if not match:
                continue
            root = ET.fromstring(archive.read(part_name))
            part_label = "頁首" if match.group(1) == "header" else "頁尾"
            part_number = match.group(2) or "1"
            for index, sdt in enumerate(_top_level_block_sdts(root), 1):
                groups.append((
                    f"[{part_label}內容控制項 {part_number}.{index}："
                    f"{_sdt_name(sdt, str(index))}]",
                    _sdt_text_blocks(sdt, include_tables=False),
                ))
            for index, table in enumerate(root.iter(f"{{{WORD_NS}}}tbl"), 1):
                groups.append((
                    f"[{part_label}表格 {part_number}.{index}]",
                    _word_table_rows(table),
                ))

    output: list[str] = []
    for marker, candidates in groups:
        missing: list[str] = []
        for value in candidates:
            normalized = re.sub(r"\s+", " ", value).strip()
            if not normalized:
                continue
            if remaining[normalized] > 0:
                remaining[normalized] -= 1
            else:
                missing.append(value)
        if missing:
            output.extend([marker, *missing])
    return output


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
        temporary = folder / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            temporary.write_bytes(data)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    return target


def extract_text_from_bytes(name: str, data: bytes) -> str:
    validate_file_payload(name, data)
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise ValueError(f"{Path(name).name} 沒有有效的 PDF 檔頭")
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF 已加密，需要先解除密碼保護")
        if len(reader.pages) > 500:
            raise ValueError(f"PDF 共 {len(reader.pages)} 頁，超過 500 頁安全上限")
        pages: list[str] = []
        for page in reader.pages:
            # A standards-compliant blank page may omit /Contents entirely.
            # pypdf's layout extractor raises KeyError for that valid shape;
            # distinguish it from a damaged content stream instead of treating
            # every extraction exception as an optional attachment failure.
            page_get = getattr(page, "get", None)
            if callable(page_get) and page_get("/Contents") is None:
                pages.append("")
                continue
            try:
                pages.append(page.extract_text(extraction_mode="layout") or "")
            except (TypeError, ValueError):
                pages.append(page.extract_text() or "")
        low_text_pages = [
            index for index, text in enumerate(pages, 1)
            if len(re.sub(r"\s+", "", text)) < 8
        ]
        if low_text_pages:
            if pdf_ocr_available():
                try:
                    ocr_pages = _ocr_pdf(data, len(reader.pages), low_text_pages)
                    for page_number, ocr_text in zip(low_text_pages, ocr_pages):
                        if ocr_text.strip():
                            pages[page_number - 1] = ocr_text
                        elif not pages[page_number - 1].strip():
                            pages[page_number - 1] = "[此頁未辨識出文字]"
                except Exception as exc:
                    detail = re.sub(r"\s+", " ", str(exc)).strip()[:180]
                    for page_number in low_text_pages:
                        original = pages[page_number - 1].strip()
                        marker = f"[此頁 OCR 失敗：{detail}]"
                        pages[page_number - 1] = f"{original}\n{marker}".strip()
            else:
                for page_number in low_text_pages:
                    original = pages[page_number - 1].strip()
                    marker = "[此頁文字層不足；本機 OCR 不可用]"
                    pages[page_number - 1] = f"{original}\n{marker}".strip()
        return "\n\n".join(f"[第 {index + 1} 頁]\n{text}" for index, text in enumerate(pages))
    if suffix == ".docx":
        _preflight_office_zip(name, data)
        doc = Document(BytesIO(data))
        lines = []
        baseline_texts: list[str] = []
        table_index = 0
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph) and block.text.strip():
                style_name = str(getattr(getattr(block, "style", None), "name", "") or "")
                if style_name.casefold().startswith(("heading", "標題")):
                    lines.append(f"[章節：{block.text.strip()}]")
                lines.append(block.text)
                baseline_texts.append(block.text)
            elif isinstance(block, Table):
                table_index += 1
                lines.append(f"[表格 {table_index}]")
                table_rows = ["\t".join(cell.text for cell in row.cells) for row in block.rows]
                lines.extend(table_rows)
                baseline_texts.extend(table_rows)
        for section_index, section in enumerate(doc.sections):
            for label, part in (("頁首", section.header), ("頁尾", section.footer)):
                values = [paragraph.text for paragraph in part.paragraphs if paragraph.text.strip()]
                if values:
                    lines.append(f"[{label} {section_index + 1}] " + " ".join(values))
                    baseline_texts.extend(values)
        lines.extend(_docx_ooxml_fallback_text(data, baseline_texts))
        lines.extend(_docx_supplementary_text(data))
        return "\n".join(lines)
    if suffix == ".pptx":
        _preflight_office_zip(name, data)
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
        _preflight_office_zip(name, data)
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
    if suffix not in {".csv", ".txt", ".md", ".json"}:
        raise ValueError(f"不支援將 {suffix or '無副檔名'} 檔案當成文字解碼")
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
    # Tabs are semantic cell delimiters for Word, PowerPoint, Excel and CSV.
    # Collapse only ordinary spaces so table columns survive chunking.
    text = re.sub(r"[ ]+", " ", text).strip()
    if not text:
        return []

    structural_marker = re.compile(
        r"^\[(?:章節：|第\s*\d+\s*頁|投影片\s*\d+|工作表：|表格\s*\d+|"
        r"內容控制項：|頁(?:首|尾)(?:內容控制項|表格))",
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
