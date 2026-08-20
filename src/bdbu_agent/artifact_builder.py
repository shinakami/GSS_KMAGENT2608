import csv
import json
import re
import textwrap
import zipfile
from io import BytesIO, StringIO
from pathlib import Path

from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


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


def infer_format(prompt: str) -> str:
    p = prompt.lower()
    rules = [
        (("ppt", "powerpoint", "簡報", "投影片"), "PowerPoint 簡報 (.pptx)"),
        (("excel", "xlsx", "試算表", "活頁簿"), "Excel 活頁簿 (.xlsx)"),
        (("word", "docx", "文件", "報告書", "報告"), "Word 文件 (.docx)"),
        (("pdf",), "PDF 文件 (.pdf)"),
        (("png", "圖片", "圖卡", "海報"), "PNG 圖卡 (.png)"),
        (("html", "網頁"), "網頁 (.html)"),
        (("csv",), "CSV 表格 (.csv)"),
        (("json",), "JSON 資料 (.json)"),
        (("zip", "壓縮檔"), "ZIP 封裝 (.zip)"),
        (("txt", "純文字"), "純文字 (.txt)"),
    ]
    for keywords, output in rules:
        if any(keyword in p for keyword in keywords):
            return output
    return "Markdown (.md)"


def wants_artifact(prompt: str) -> bool:
    p = prompt.lower()
    file_words = ("檔案", "文件", "下載", "匯出", "產出", "生成", "製作", "建立", "做成", "整理成")
    format_words = ("pdf", "word", "docx", "excel", "xlsx", "ppt", "powerpoint", "簡報", "投影片", "csv", "json", "html", "網頁", "markdown", "txt", "png", "圖片", "圖卡", "海報", "zip", "壓縮檔", "報告")
    return any(word in p for word in file_words) and any(word in p for word in format_words)


def _plain(text: str) -> str:
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", text).replace("```", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return _normalize_office_text(text)


def _normalize_office_text(text: str) -> str:
    """Convert common model-authored LaTeX to readable Office text."""
    value = str(text)
    value = re.sub(r"\\xrightarrow\s*\{([^{}]*)\}", r"—\1→", value)
    value = re.sub(r"\\xleftarrow\s*\{([^{}]*)\}", r"←\1—", value)
    value = re.sub(r"\\rightarrow\b", "→", value)
    value = re.sub(r"\\leftarrow\b", "←", value)
    value = re.sub(r"\\(?:begin|end)\s*\{[^{}]*\}", "", value)
    value = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1/\2", value)
    value = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", value)
    symbols = {
        "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "theta": "θ",
        "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "phi": "φ", "omega": "ω",
        "times": "×", "div": "÷", "leq": "≤", "geq": "≥", "neq": "≠",
        "pm": "±", "infty": "∞", "approx": "≈", "item": "•",
    }
    for command, replacement in symbols.items():
        value = re.sub(r"\\" + command + r"\b", replacement, value)
    value = re.sub(r"\\[A-Za-z]+\s*\{([^{}]*)\}", r"\1", value)
    value = re.sub(r"\$([^$]+)\$", r"\1", value)
    return value.strip()


def _add_inline_runs(paragraph, text: str) -> None:
    """Convert Markdown emphasis/code into actual Word runs."""
    value = _normalize_office_text(text)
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
    ]
    return str(next((p for p in candidates if p.exists()), "")) or None


def _docx(text: str) -> bytes:
    doc = Document()
    for line in text.splitlines():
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
    output = BytesIO()
    doc.save(output)
    return output.getvalue()


def _pdf(text: str) -> bytes:
    output = BytesIO()
    font_name = "Helvetica"
    path = _font_path()
    if path:
        font_name = "CJK"
        try:
            pdfmetrics.registerFont(TTFont(font_name, path))
        except Exception:
            font_name = "Helvetica"
    styles = getSampleStyleSheet()
    body = ParagraphStyle("CJKBody", parent=styles["BodyText"], fontName=font_name, fontSize=10.5, leading=16)
    title = ParagraphStyle("CJKTitle", parent=styles["Heading1"], fontName=font_name, fontSize=18, leading=24)
    story = []
    for line in _plain(text).splitlines():
        escaped = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        story.append(Paragraph(escaped or "&nbsp;", title if len(story) == 0 else body))
        story.append(Spacer(1, 5))
    SimpleDocTemplate(output, pagesize=A4, rightMargin=45, leftMargin=45, topMargin=45, bottomMargin=45).build(story)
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


def _xlsx(text: str) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "產出資料"
    for row in _rows(text):
        ws.append(row)
    for column in ws.columns:
        letter = column[0].column_letter
        ws.column_dimensions[letter].width = min(60, max(12, max(len(str(c.value or "")) for c in column) + 2))
    output = BytesIO()
    wb.save(output)
    return output.getvalue()


def _pptx(text: str) -> bytes:
    prs = Presentation()
    sections = re.split(r"\n(?=#{1,2}\s)", text)
    if len(sections) == 1:
        sections = [text[i : i + 1200] for i in range(0, len(text), 1200)]
    for index, section in enumerate(sections[:30]):
        lines = [re.sub(r"^#+\s*", "", line).strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = lines[0][:100]
        frame = slide.placeholders[1].text_frame
        frame.clear()
        for line in lines[1:12]:
            p = frame.paragraphs[0] if not frame.text else frame.add_paragraph()
            p.text = re.sub(r"^[-*]\s*", "", line)
            p.font.size = Pt(20)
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
    lines = lines[:38]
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
        csv.writer(stream).writerows(_rows(text))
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
