import csv
import json
import os
import re
import textwrap
import zipfile
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt as DocxPt, RGBColor
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Pt as PptxPt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

from .document_ir import normalize_document_text


FORMAT_INFO = {
    "Markdown (.md)": ("md", "text/markdown"),
    "純文字 (.txt)": ("txt", "text/plain"),
    "Word 文件 (.docx)": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "PDF 文件 (.pdf)": ("pdf", "application/pdf"),
    "Excel 活頁簿 (.xlsx)": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "PowerPoint 簡報 (.pptx)": ("pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation"),
    "網頁 (.html)": ("html", "text/html"),
    "CSV 表格 (.csv)": ("csv", "text/csv"),
    "JSON 資料 (.json)": ("json", "application/json"),
    "PNG 圖卡 (.png)": ("png", "image/png"),
    "ZIP 封裝 (.zip)": ("zip", "application/zip"),
}

EXTENSION_TO_FORMAT = {extension: label for label, (extension, _) in FORMAT_INFO.items()}


def parse_file_blocks(text: str) -> list[dict]:
    pattern = re.compile(r"<<<FILE:\s*([^>]+?)\s*>>>\s*(.*?)\s*<<<END_FILE>>>", re.DOTALL | re.IGNORECASE)
    files = []
    for name, content in pattern.findall(text):
        safe_name = re.sub(r"[^\w.()\-\u4e00-\u9fff]", "_", Path(name.strip()).name)
        extension = Path(safe_name).suffix.lower().lstrip(".")
        if extension not in EXTENSION_TO_FORMAT:
            safe_name += ".md"
            extension = "md"
        files.append({"name": safe_name, "content": content.strip(), "format": EXTENSION_TO_FORMAT[extension]})
    return files


def without_file_markers(text: str) -> str:
    blocks = parse_file_blocks(text)
    if not blocks:
        return text
    return "\n\n".join(f"### {block['name']}\n\n{block['content']}" for block in blocks)


_FORMAT_KEYWORDS = [
    (("powerpoint", "pptx", "ppt", "簡報", "投影片"), "PowerPoint 簡報 (.pptx)"),
    (("excel", "xlsx", "試算表", "活頁簿"), "Excel 活頁簿 (.xlsx)"),
    (("word", "docx"), "Word 文件 (.docx)"),
    (("pdf",), "PDF 文件 (.pdf)"),
    (("png", "圖卡", "海報"), "PNG 圖卡 (.png)"),
    (("html", "網頁"), "網頁 (.html)"),
    (("csv",), "CSV 表格 (.csv)"),
    (("json",), "JSON 資料 (.json)"),
    (("zip", "壓縮檔"), "ZIP 封裝 (.zip)"),
    (("txt", "純文字"), "純文字 (.txt)"),
    (("markdown", " md"), "Markdown (.md)"),
]


def infer_formats(prompt: str) -> list[str]:
    p = str(prompt).casefold()
    target = p
    conversions = list(re.finditer(r"(?:轉成|轉為|輸出成|另存為|匯出成|convert\s+to)\s*", p))
    if conversions:
        target = p[conversions[-1].end():]
    matches = []
    for keywords, label in _FORMAT_KEYWORDS:
        positions = [target.find(keyword) for keyword in keywords if target.find(keyword) >= 0]
        if positions:
            matches.append((min(positions), label))
    if not matches and conversions:
        return infer_formats(target)
    if not matches and any(word in p for word in ("文件", "報告書", "報告")):
        return ["Word 文件 (.docx)"]
    if not matches:
        return ["Markdown (.md)"]
    return list(dict.fromkeys(label for _position, label in sorted(matches)))


def infer_format(prompt: str) -> str:
    return infer_formats(prompt)[0]


def wants_artifact(prompt: str) -> bool:
    p = prompt.lower()
    file_words = (
        "檔案", "文件", "下載", "匯出", "產出", "產製", "生成", "產生", "製作",
        "建立", "做成", "整理成", "總結成", "彙整成", "合併成", "另存為",
    )
    format_words = ("pdf", "word", "docx", "excel", "xlsx", "ppt", "powerpoint", "簡報", "投影片", "csv", "json", "html", "網頁", "markdown", "txt", "png", "圖片", "圖卡", "海報", "zip", "壓縮檔", "報告")
    return any(word in p for word in file_words) and any(word in p for word in format_words)


def _plain(text: str) -> str:
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text).replace("```", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return _normalize_office_text(text)


def _normalize_office_text(text: str) -> str:
    """Convert common model-authored LaTeX to readable Office text."""
    return normalize_document_text(text)


def _add_inline_runs(paragraph, text: str) -> None:
    """Convert Markdown emphasis/code into actual Word runs."""
    value = normalize_document_text(text, strip_markdown=False)
    token_pattern = re.compile(r"(\*\*.+?\*\*|__.+?__|`[^`]*`)")
    cursor = 0
    for match in token_pattern.finditer(value):
        if match.start() > cursor:
            paragraph.add_run(value[cursor:match.start()])
        token = match.group(0)
        run = paragraph.add_run(token[2:-2] if token.startswith(("**", "__")) else token[1:-1])
        if token.startswith(("**", "__")):
            run.bold = True
        cursor = match.end()
    if cursor < len(value):
        paragraph.add_run(value[cursor:])
    for run in paragraph.runs:
        run.text = run.text.replace("**", "").replace("__", "").replace("`", "")


def _font_path() -> str | None:
    candidates = [
        Path("C:/Windows/Fonts/msjh.ttc"),
        Path("C:/Windows/Fonts/msjh.ttf"),
        Path("C:/Windows/Fonts/mingliu.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/System/Library/Fonts/STHeiti Medium.ttc"),
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ]
    return str(next((p for p in candidates if p.exists()), "")) or None


def _register_pdf_cjk_font() -> str:
    """Return a PDF font proven capable of encoding representative CJK text.

    Helvetica cannot encode Chinese.  Silently falling back to it produced a
    syntactically valid PDF whose visible content was boxes or missing glyphs.
    Prefer an embedded local font and use ReportLab's Traditional-Chinese CID
    font only as a validated fallback; if neither is available, fail closed so
    ArtifactService can preserve a labelled text candidate.
    """
    failures: list[str] = []
    path = _font_path()
    if path:
        try:
            font_name = "BDBU-CJK"
            pdfmetrics.registerFont(TTFont(font_name, path))
            font = pdfmetrics.getFont(font_name)
            char_map = getattr(getattr(font, "face", None), "charToGlyph", {})
            missing = [char for char in "藥品智慧監測中文" if ord(char) not in char_map]
            if not missing:
                return font_name
            failures.append(f"{Path(path).name} 缺少字形：{''.join(missing)}")
        except Exception as exc:
            failures.append(f"{Path(path).name}: {exc}")
    try:
        # MSung-Light is ReportLab's Unicode Traditional-Chinese Type-0 font
        # and round-trips correctly through pypdf's ToUnicode extraction.
        pdfmetrics.registerFont(UnicodeCIDFont("MSung-Light"))
        pdfmetrics.stringWidth("藥品智慧監測中文", "MSung-Light", 10)
        return "MSung-Light"
    except Exception as exc:
        failures.append(f"MSung-Light: {exc}")
    raise RuntimeError("找不到可安全產生中文 PDF 的 CJK 字型：" + "；".join(failures))


def _markdown_table_at(lines: list[str], index: int) -> tuple[list[list[str]], int] | None:
    if index + 1 >= len(lines) or "|" not in lines[index]:
        return None
    headers = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
    separators = [cell.strip() for cell in lines[index + 1].strip().strip("|").split("|")]
    if (
        not headers
        or len(headers) != len(separators)
        or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in separators)
    ):
        return None
    rows = [headers]
    cursor = index + 2
    while cursor < len(lines) and "|" in lines[cursor] and lines[cursor].strip():
        values = [cell.strip() for cell in lines[cursor].strip().strip("|").split("|")]
        if len(values) != len(headers):
            break
        rows.append(values)
        cursor += 1
    return rows, cursor


def _set_docx_style_font(style, name: str, size: float, *, bold: bool = False, color: str = "") -> None:
    style.font.name = name
    style.font.size = DocxPt(size)
    style.font.bold = bold
    if color:
        style.font.color.rgb = RGBColor.from_string(color)
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)


def _add_docx_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run("第 ")
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instruction, separate, end])
    paragraph.add_run(" 頁")


def _configure_docx_document(doc: Document) -> None:
    font_name = "Microsoft JhengHei"
    normal = doc.styles["Normal"]
    _set_docx_style_font(normal, font_name, 11)
    normal.paragraph_format.line_spacing = 1.35
    normal.paragraph_format.space_after = DocxPt(6)
    heading_specs = {
        "Heading 1": (16, "17324D"),
        "Heading 2": (14, "244A68"),
        "Heading 3": (12, "315E7D"),
    }
    for style_name, (size, color) in heading_specs.items():
        style = doc.styles[style_name]
        _set_docx_style_font(style, font_name, size, bold=True, color=color)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = DocxPt(12)
        style.paragraph_format.space_after = DocxPt(6)
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.0)
        section.left_margin = Cm(2.3)
        section.right_margin = Cm(2.3)
        footer = section.footer.paragraphs[0]
        _add_docx_page_number(footer)
        for run in footer.runs:
            run.font.name = font_name
            run.font.size = DocxPt(9)
            run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), font_name)
    doc.core_properties.author = "BDBU AI 助理"
    doc.core_properties.subject = "BDBU 知識內容產製"


def _docx(text: str) -> bytes:
    doc = Document()
    _configure_docx_document(doc)
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        parsed_table = _markdown_table_at(lines, index)
        if parsed_table is not None:
            rows, index = parsed_table
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            table.autofit = True
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for row_index, values in enumerate(rows):
                for column, value in enumerate(values):
                    cell = table.cell(row_index, column)
                    cell.text = ""
                    _add_inline_runs(cell.paragraphs[0], value)
                    if row_index == 0:
                        for run in cell.paragraphs[0].runs:
                            run.bold = True
            header_properties = table.rows[0]._tr.get_or_add_trPr()
            repeat = OxmlElement("w:tblHeader")
            repeat.set(qn("w:val"), "true")
            header_properties.append(repeat)
            continue
        if line.startswith("### "):
            paragraph = doc.add_heading(level=3)
            _add_inline_runs(paragraph, line[4:])
        elif line.startswith("## "):
            paragraph = doc.add_heading(level=2)
            _add_inline_runs(paragraph, line[3:])
        elif line.startswith("# "):
            paragraph = doc.add_heading(level=1)
            _add_inline_runs(paragraph, line[2:])
        elif line.startswith(("- ", "* ")):
            paragraph = doc.add_paragraph(style="List Bullet")
            _add_inline_runs(paragraph, line[2:])
        elif re.match(r"^\d+\. ", line):
            paragraph = doc.add_paragraph(style="List Number")
            _add_inline_runs(paragraph, re.sub(r"^\d+\. ", "", line))
        else:
            paragraph = doc.add_paragraph()
            _add_inline_runs(paragraph, line)
        index += 1
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def _pdf(text: str) -> bytes:
    output = BytesIO()
    font_name = _register_pdf_cjk_font()
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "CJKBody", parent=styles["BodyText"], fontName=font_name,
        fontSize=10.5, leading=16, spaceAfter=5, wordWrap="CJK",
    )
    heading_styles = {
        1: ParagraphStyle(
            "CJKHeading1", parent=styles["Heading1"], fontName=font_name,
            fontSize=18, leading=24, textColor=colors.HexColor("#17324D"),
            spaceBefore=10, spaceAfter=8, keepWithNext=True, wordWrap="CJK",
        ),
        2: ParagraphStyle(
            "CJKHeading2", parent=styles["Heading2"], fontName=font_name,
            fontSize=14, leading=20, textColor=colors.HexColor("#244A68"),
            spaceBefore=9, spaceAfter=6, keepWithNext=True, wordWrap="CJK",
        ),
        3: ParagraphStyle(
            "CJKHeading3", parent=styles["Heading3"], fontName=font_name,
            fontSize=12, leading=18, textColor=colors.HexColor("#315E7D"),
            spaceBefore=7, spaceAfter=5, keepWithNext=True, wordWrap="CJK",
        ),
    }
    footer_style = ParagraphStyle(
        "CJKFooter", parent=styles["BodyText"], fontName=font_name,
        fontSize=8.5, leading=10, alignment=TA_CENTER, textColor=colors.HexColor("#5B6573"),
    )
    story = []
    lines = _normalize_office_text(text).splitlines()
    index = 0
    document_title = next((_plain(line) for line in lines if _plain(line).strip()), "BDBU 文件")

    def escaped(value: str) -> str:
        # Some Windows CJK TTC fonts display these mathematical glyphs but map
        # them to NUL during PDF extraction. ASCII preserves both rendering and
        # machine-verifiable content.
        value = value.replace("≥", ">=").replace("≤", "<=").replace("≠", "!=")
        return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    while index < len(lines):
        parsed_table = _markdown_table_at(lines, index)
        if parsed_table is not None:
            rows, index = parsed_table
            column_width = (A4[0] - 90) / max(1, len(rows[0]))
            table = Table(
                [[Paragraph(escaped(_plain(cell)) or "&nbsp;", body) for cell in row] for row in rows],
                repeatRows=1,
                colWidths=[column_width] * len(rows[0]),
                splitByRow=1,
            )
            table.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8EEF6")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#7A8794")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]))
            story.extend([table, Spacer(1, 7)])
            continue
        raw = lines[index]
        if raw.strip() in {"[[PAGE_BREAK]]", "\f"}:
            story.append(PageBreak())
            index += 1
            continue
        line = _plain(raw)
        heading = re.match(r"^(#{1,6})\s+", raw)
        style = heading_styles[min(3, len(heading.group(1)))] if heading else body
        story.append(Paragraph(escaped(line) or "&nbsp;", style))
        story.append(Spacer(1, 5))
        index += 1
    document = SimpleDocTemplate(
        output, pagesize=A4, rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=48,
        title=document_title, author="BDBU AI 助理", subject="BDBU 知識內容產製",
    )

    def draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(font_name, footer_style.fontSize)
        canvas.setFillColor(colors.HexColor("#5B6573"))
        canvas.drawCentredString(A4[0] / 2, 24, f"第 {doc.page} 頁")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output.getvalue()


def _rows(text: str) -> list[list[str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    table = [line for line in lines if "|" in line and not re.fullmatch(r"[|:\- ]+", line)]
    if table:
        return [[cell.strip() for cell in line.strip("|").split("|")] for line in table]
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            headers = list(parsed[0])
            return [headers] + [[str(item.get(h, "")) for h in headers] for item in parsed]
    except Exception:
        pass
    return [[line] for line in lines]


def _safe_spreadsheet_cell(value: object) -> str:
    """Neutralize formula injection unless an administrator explicitly opts in."""
    text = normalize_document_text(str(value))
    allow_formulas = os.getenv("BDBU_ALLOW_GENERATED_FORMULAS", "false").strip().casefold() in {
        "1", "true", "yes", "on",
    }
    if allow_formulas:
        return text
    stripped = text.lstrip()
    # Signed numeric data is not executable and should remain numeric-looking
    # in exported CSV/XLSX cells.  Everything else beginning with a spreadsheet
    # formula trigger is emitted as literal text.
    if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?%?", stripped):
        return text
    if stripped.startswith(("=", "+", "-", "@")):
        leading = text[:len(text) - len(stripped)]
        return leading + "'" + stripped
    return text


def _xlsx(text: str) -> bytes:
    from openpyxl.styles import Alignment
    wb = Workbook()
    ws = wb.active
    ws.title = "產出資料"
    rows = _rows(text)
    for row in rows:
        ws.append([_safe_spreadsheet_cell(cell) for cell in row])
    table_lines = {line.strip() for line in text.splitlines() if "|" in line}
    narrative = [line.strip() for line in text.splitlines() if line.strip() and line.strip() not in table_lines]
    if table_lines and narrative:
        notes = wb.create_sheet("說明")
        for line in narrative:
            notes.append([_plain(line)])
    for column in ws.columns:
        letter = column[0].column_letter
        ws.column_dimensions[letter].width = min(60, max(12, max(len(str(c.value or "")) for c in column) + 2))
    for sheet in wb.worksheets:
        for row in sheet:
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.freeze_panes = "A2"
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
        sheet.page_setup.fitToWidth = 1
        sheet.page_setup.fitToHeight = 0
    output = BytesIO()
    wb.save(output)
    return output.getvalue()


def _pptx(text: str) -> bytes:
    prs = Presentation()
    sections = re.split(r"\n(?=#{1,2}\s)", text)
    expanded = []
    for section in sections:
        lines = [re.sub(r"^#+\s*", "", line).strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        title = normalize_document_text(lines[0])
        body = [normalize_document_text(line) for line in lines[1:]]
        # Budget approximate display rows, not just source newline count.
        # Keep every character; split oversized paragraphs across slides.
        chunks, chunk, used = [], [], 0
        for line in body:
            pieces, piece, width = [], "", 0
            for char in line:
                units = 2 if ord(char) > 255 else 1
                if width + units > 420:
                    pieces.append(piece)
                    piece, width = "", 0
                piece += char
                width += units
            pieces.append(piece)
            for piece in pieces:
                rows = max(1, (sum(2 if ord(c) > 255 else 1 for c in piece) + 59) // 60)
                if chunk and used + rows > 10:
                    chunks.append(chunk)
                    chunk, used = [], 0
                chunk.append(piece)
                used += rows
        if chunk or not chunks:
            chunks.append(chunk)
        expanded.extend((title if index == 0 else f"{title}（續 {index + 1}）", chunk) for index, chunk in enumerate(chunks))
    if len(expanded) > 200:
        raise ValueError(f"PPTX 需要 {len(expanded)} 張投影片，超過 200 張安全上限；請改用 Word 或 PDF")
    for title, body in expanded:
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = title
        frame = slide.placeholders[1].text_frame
        frame.clear()
        for line in body:
            p = frame.paragraphs[0] if not frame.text else frame.add_paragraph()
            p.text = re.sub(r"^[-*]\s*", "", line)
            p.font.size = PptxPt(20)
    output = BytesIO()
    prs.save(output)
    return output.getvalue()


def _png(text: str) -> bytes:
    width, margin = 1400, 90
    font_path = _font_path()
    font = ImageFont.truetype(font_path, 34) if font_path else ImageFont.load_default()
    title_font = ImageFont.truetype(font_path, 48) if font_path else font
    lines = []
    for raw in _plain(text).splitlines():
        lines.extend(textwrap.wrap(raw, width=38) or [""])
    if len(lines) > 200:
        raise ValueError(f"PNG 需要呈現 {len(lines)} 行，超過 200 行安全上限；請改用 PDF 或 PPTX")
    height = max(700, margin * 2 + 90 + len(lines) * 50)
    image = Image.new("RGB", (width, height), "#F4F7FB")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((45, 45, width - 45, height - 45), radius=32, fill="white", outline="#D8E1EE", width=3)
    title = lines.pop(0) if lines else "知識庫內容"
    draw.text((margin, margin), title, font=title_font, fill="#17324D")
    y = margin + 90
    for line in lines:
        draw.text((margin, y), line, font=font, fill="#263746")
        y += 50
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def build_artifact(text: str, format_label: str, base_name: str = "knowledge_output") -> tuple[bytes, str, str]:
    ext, mime = FORMAT_INFO[format_label]
    if ext in {"md", "txt"}:
        data = text.encode("utf-8-sig")
    elif ext == "docx":
        data = _docx(text)
    elif ext == "pdf":
        data = _pdf(text)
    elif ext == "xlsx":
        data = _xlsx(text)
    elif ext == "pptx":
        data = _pptx(text)
    elif ext == "html":
        body = "<br>\n".join(line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for line in text.splitlines())
        data = f"<!doctype html><html lang='zh-Hant'><meta charset='utf-8'><title>知識庫產出</title><body>{body}</body></html>".encode("utf-8")
    elif ext == "csv":
        stream = StringIO()
        csv.writer(stream).writerows(
            [[_safe_spreadsheet_cell(cell) for cell in row] for row in _rows(text)]
        )
        data = stream.getvalue().encode("utf-8-sig")
    elif ext == "json":
        try:
            data = json.dumps(json.loads(text), ensure_ascii=False, indent=2).encode("utf-8")
        except Exception:
            data = json.dumps({"content": text}, ensure_ascii=False, indent=2).encode("utf-8")
    elif ext == "png":
        data = _png(text)
    else:
        output = BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{base_name}.md", text.encode("utf-8"))
            archive.writestr(f"{base_name}.docx", _docx(text))
            archive.writestr(f"{base_name}.pdf", _pdf(text))
        data = output.getvalue()
    return data, f"{base_name}.{ext}", mime
