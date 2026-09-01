"""Auditable web research: full text, stable citations, quality scoring and claim checks."""

from __future__ import annotations

import ipaddress
import hashlib
import json
import os
import re
import socket
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from io import BytesIO
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from pypdf import PdfReader

from .chat_jobs import ChatJobCancelled, emit_progress
from .knowledge_grounding import extract_facts
from .response_integrity import (
    _DANGLING_LABEL_RE,
    _TABLE_SEPARATOR_RE,
    remove_orphan_markdown,
)
from .web_retrieval import rank_web_evidence
from .web_browser import render_public_page
from .sqlite_utils import sqlite_connection


USER_AGENT = "BDBU-Agent/1.0 (+web research; user-initiated)"
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
_CACHE_LOCK = threading.RLock()
_SEARCH_CACHE: dict[str, tuple[float, list[dict]]] = {}
_FETCH_CACHE: dict[str, tuple[float, dict]] = {}
_WEB_CITATION_GROUP = re.compile(r"\[(?=[^\]]*\bS\d+\b)[^\]]+\]", re.IGNORECASE)
_OFFICIAL_MARKET_HOSTS = {
    "mis.twse.com.tw",
    "openapi.twse.com.tw",
    "www.tpex.org.tw",
}
_US_MARKET_RE = re.compile(
    r"美股|美國股市|道瓊|標普(?:\s*500)?|那斯達克|納斯達克|"
    r"S&P\s*500|NASDAQ|DOW(?:\s+JONES)?|NYSE",
    re.IGNORECASE,
)
_TW_MARKET_RE = re.compile(
    r"台股|臺股|台灣股市|臺灣股市|加權指數|櫃買",
    re.IGNORECASE,
)
_UNSAFE_RESULT_RE = re.compile(
    r"(?:成人|色情|情色|裸聊|AV片|無碼|h動漫|禁漫|missav|njav|porn|xxx|casino|賭場)",
    re.IGNORECASE,
)


def _query_cache_database() -> Path:
    configured = os.getenv("BDBU_WEB_QUERY_CACHE_DB", "").strip()
    return Path(configured or Path(__file__).resolve().parents[2] / ".bdbu_data" / "web_query_cache.sqlite3")


def _durable_search_cache_get(cache_key: str) -> list[dict] | None:
    database = _query_cache_database()
    if not database.exists():
        return None
    try:
        with sqlite_connection(database, timeout=5) as connection:
            row = connection.execute(
                "SELECT results_json,expires_at FROM web_query_cache WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
            if row is None or float(row[1]) <= time.time():
                return None
            value = json.loads(row[0])
            return [dict(item) for item in value] if isinstance(value, list) else None
    except Exception:
        return None


def _durable_search_cache_put(cache_key: str, sources: list[dict]) -> None:
    database = _query_cache_database()
    database.parent.mkdir(parents=True, exist_ok=True)
    try:
        ttl = max(30, int(os.getenv("BDBU_WEB_SEARCH_CACHE_SECONDS", "300")))
    except (TypeError, ValueError):
        ttl = 300
    try:
        with sqlite_connection(database, timeout=10) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS web_query_cache(
                       cache_key TEXT PRIMARY KEY, results_json TEXT NOT NULL,
                       expires_at REAL NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
            )
            connection.execute(
                "INSERT OR REPLACE INTO web_query_cache VALUES(?,?,?,CURRENT_TIMESTAMP)",
                (cache_key, json.dumps(sources, ensure_ascii=False), time.time() + ttl),
            )
    except Exception:
        # Search remains available if a cache file is temporarily locked.
        return


def _research_cache_key(queries: list[str], mode: str) -> str:
    payload = json.dumps({"queries": queries, "mode": mode}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _research_cache_get(cache_key: str) -> tuple[list[dict], dict] | None:
    database = _query_cache_database()
    if not database.exists():
        return None
    try:
        with sqlite_connection(database, timeout=5) as connection:
            row = connection.execute(
                "SELECT sources_json,audit_json,expires_at FROM web_research_cache WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
        if row is None or float(row[2]) <= time.time():
            return None
        sources, audit = json.loads(row[0]), json.loads(row[1])
        if isinstance(sources, list) and isinstance(audit, dict):
            return [dict(item) for item in sources], dict(audit)
    except Exception:
        return None
    return None


def _research_cache_put(cache_key: str, sources: list[dict], audit: dict) -> None:
    database = _query_cache_database()
    database.parent.mkdir(parents=True, exist_ok=True)
    try:
        ttl = max(30, int(os.getenv("BDBU_WEB_RESEARCH_CACHE_SECONDS", "300")))
    except (TypeError, ValueError):
        ttl = 300
    cache_sources = [
        {key: value for key, value in item.items() if key != "citation_id"}
        for item in sources
    ]
    try:
        with sqlite_connection(database, timeout=10) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS web_research_cache(
                       cache_key TEXT PRIMARY KEY, sources_json TEXT NOT NULL,
                       audit_json TEXT NOT NULL, expires_at REAL NOT NULL,
                       updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"""
            )
            connection.execute(
                "INSERT OR REPLACE INTO web_research_cache VALUES(?,?,?,?,CURRENT_TIMESTAMP)",
                (
                    cache_key, json.dumps(cache_sources, ensure_ascii=False),
                    json.dumps(audit, ensure_ascii=False), time.time() + ttl,
                ),
            )
    except Exception:
        return


def canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = urlencode(
        [(key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
         if not key.lower().startswith("utm_") and key.lower() not in TRACKING_KEYS]
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", query, ""))


def _assert_public_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("只允許公開 HTTP/HTTPS 網址")
    hostname = parts.hostname.lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        raise ValueError("禁止讀取本機或內部網址")
    for item in socket.getaddrinfo(hostname, parts.port or (443 if parts.scheme == "https" else 80)):
        address = ipaddress.ip_address(item[4][0])
        if not address.is_global:
            raise ValueError("禁止讀取本機、保留或內部網路位址")


def _meta_content(soup: BeautifulSoup, *names: str) -> str:
    lowered = {name.casefold() for name in names}
    for tag in soup.find_all("meta"):
        key = str(tag.get("property") or tag.get("name") or "").casefold()
        if key in lowered and tag.get("content"):
            return str(tag["content"]).strip()
    return ""


def _extract_html(data: bytes, encoding: str | None) -> tuple[str, str, dict]:
    soup = BeautifulSoup(data, "html.parser", from_encoding=encoding)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    metadata = {
        "author": _meta_content(soup, "author", "article:author", "parsely-author"),
        "published_at": _meta_content(
            soup, "article:published_time", "date", "datepublished", "parsely-pub-date"
        ),
        "modified_at": _meta_content(soup, "article:modified_time", "last-modified", "datemodified"),
        "publisher": _meta_content(soup, "og:site_name", "publisher"),
        "description": _meta_content(soup, "description", "og:description"),
    }
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            payload = json.loads(script.string or "null")
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        records = payload if isinstance(payload, list) else [payload]
        for record in records:
            if not isinstance(record, dict):
                continue
            for target, keys in {
                "published_at": ("datePublished",),
                "modified_at": ("dateModified",),
                "author": ("author",),
                "publisher": ("publisher",),
            }.items():
                if metadata[target]:
                    continue
                value = next((record.get(key) for key in keys if record.get(key)), "")
                if isinstance(value, dict):
                    value = value.get("name", "")
                elif isinstance(value, list):
                    value = ", ".join(
                        str(item.get("name", "") if isinstance(item, dict) else item) for item in value
                    )
                metadata[target] = str(value or "").strip()
    table_sections = []
    for table_index, table in enumerate(soup.find_all("table"), 1):
        rows = []
        for row in table.find_all("tr"):
            cells = [re.sub(r"\s+", " ", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
            if any(cells):
                rows.append("\t".join(cells))
        if rows:
            table_sections.append(f"[表格 {table_index}]\n" + "\n".join(rows))
        table.decompose()
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = [re.sub(r"\s+", " ", value).strip() for value in root.stripped_strings]
    text = "\n".join(value for value in [*lines, *table_sections] if value)
    metadata["table_count"] = len(table_sections)
    return title, text, metadata


def _extract_pdf(data: bytes) -> tuple[str, dict]:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise ValueError("PDF 已加密")
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text(extraction_mode="layout") or "")
        except (TypeError, ValueError, KeyError):
            pages.append(page.extract_text() or "")
    low_text_pages = [
        index for index, value in enumerate(pages, 1) if len(re.sub(r"\s+", "", value)) < 8
    ]
    ocr_pages = 0
    ocr_error = ""
    if low_text_pages:
        try:
            from .document_loader import _ocr_pdf, pdf_ocr_available
            if pdf_ocr_available():
                allowed = low_text_pages[:100]
                values = _ocr_pdf(data, len(reader.pages), allowed)
                for page_number, value in zip(allowed, values):
                    if value.strip():
                        pages[page_number - 1] = value
                        ocr_pages += 1
            else:
                ocr_error = "Tesseract/Poppler unavailable"
        except Exception as exc:
            ocr_error = str(exc)[:300]
    table_sections: list[str] = []
    try:
        import pdfplumber
        maximum_pages = max(1, min(500, int(os.getenv("BDBU_WEB_PDF_TABLE_MAX_PAGES", "100"))))
        with pdfplumber.open(BytesIO(data)) as document:
            for page_number, page in enumerate(document.pages[:maximum_pages], 1):
                for table_number, table in enumerate(page.extract_tables() or [], 1):
                    rows = [
                        "\t".join(re.sub(r"\s+", " ", str(cell or "")).strip() for cell in row)
                        for row in table if row
                    ]
                    if rows:
                        table_sections.append(
                            f"[第 {page_number} 頁表格 {table_number}]\n" + "\n".join(rows)
                        )
    except (ImportError, OSError, ValueError):
        pass
    body = "\n\n".join(
        f"[第 {index} 頁]\n{value.strip()}" for index, value in enumerate(pages, 1) if value.strip()
    )
    return "\n\n".join([body, *table_sections]).strip(), {
        "page_count": len(reader.pages),
        "ocr_pages": ocr_pages,
        "ocr_error": ocr_error,
        "table_count": len(table_sections),
    }


def _extract_json(data: bytes, encoding: str | None) -> tuple[str, dict]:
    """Turn public JSON APIs into stable, human-readable evidence text."""
    decoded = data.decode(encoding or "utf-8", errors="replace").lstrip("\ufeff\r\n\t ")
    payload = json.loads(decoded)
    lines: list[str] = []
    field_labels = {
        "Date": "日期", "TradeVolume": "成交股數", "TradeValue": "成交金額",
        "Transaction": "成交筆數", "TAIEX": "發行量加權股價指數", "Change": "漲跌點數",
        "Open": "開盤", "High": "最高", "Low": "最低", "Close": "收盤",
        "d": "日期", "t": "時間", "n": "指數名稱", "o": "開盤",
        "h": "最高", "l": "最低", "z": "最新指數", "y": "昨收指數",
    }

    def visit(value, prefix: str = "") -> None:
        if isinstance(value, dict):
            scalar = []
            nested = []
            for key, item in value.items():
                field = field_labels.get(str(key), str(key))
                label = f"{prefix}.{field}" if prefix else field
                if isinstance(item, (dict, list)):
                    nested.append((label, item))
                else:
                    scalar.append(f"{label}={item}")
            if scalar:
                lines.append("；".join(scalar))
            for label, item in nested:
                visit(item, label)
            return
        if isinstance(value, list):
            ordered = value
            if len(value) > 2 and all(isinstance(item, dict) for item in value):
                # Market/statistical APIs commonly return oldest first. Put the
                # latest dated records at the beginning so a bounded evidence
                # context never drops the value the user actually asked for.
                dated = all("Date" in item or "d" in item for item in value)
                if dated:
                    ordered = list(reversed(value))
            for index, item in enumerate(ordered, 1):
                visit(item, f"{prefix}[{index}]" if prefix else f"record[{index}]")
            return
        lines.append(f"{prefix}={value}" if prefix else str(value))

    visit(payload)
    return "\n".join(line for line in lines if line.strip()), {
        "record_count": len(payload) if isinstance(payload, list) else 1,
        "table_count": 0,
    }


def _response_bytes(response, maximum_bytes: int = 12 * 1024 * 1024) -> bytes:
    if not hasattr(response, "iter_content"):
        data = bytes(response.content)
        if len(data) > maximum_bytes:
            raise ValueError("網頁內容超過 12 MB")
        return data
    values = bytearray()
    for block in response.iter_content(chunk_size=64 * 1024):
        if not block:
            continue
        values.extend(block)
        if len(values) > maximum_bytes:
            raise ValueError("網頁內容超過 12 MB")
    return bytes(values)


def _needs_javascript(data: bytes, text: str) -> bool:
    sample = data[:200000].decode("utf-8", errors="ignore").casefold()
    app_shell = any(marker in sample for marker in ('id="__next"', 'id="root"', 'id="app"'))
    explicit = "enable javascript" in sample or "javascript is required" in sample
    return explicit or (app_shell and len(text) < 1000)


def fetch_source(source: dict, timeout: float = 8, max_chars: int | None = None) -> dict:
    """Fetch one public result while validating every redirect target."""
    enriched = dict(source)
    url = enriched["url"]
    cache_key = canonical_url(url)
    with _CACHE_LOCK:
        cached = _FETCH_CACHE.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return score_source_quality({**enriched, **cached[1], "queries": enriched.get("queries", [])})
    try:
        session = requests.Session()
        for _ in range(5):
            _assert_public_url(url)
            response = session.get(
                url,
                timeout=timeout,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "application/json,text/html,application/pdf,text/plain;q=0.9,*/*;q=0.2",
                },
                allow_redirects=False,
                stream=True,
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("location")
                getattr(response, "close", lambda: None)()
                if not location:
                    raise ValueError("重新導向沒有目標網址")
                url = urljoin(url, location)
                continue
            response.raise_for_status()
            data = _response_bytes(response)
            getattr(response, "close", lambda: None)()
            content_type = response.headers.get("content-type", "").lower()
            stripped = data.lstrip()
            looks_like_json = stripped.startswith((b"{", b"["))
            if "pdf" in content_type or urlsplit(url).path.lower().endswith(".pdf"):
                title, text = enriched.get("title", ""), ""
                text, metadata = _extract_pdf(data)
                kind = "pdf"
            elif "json" in content_type or looks_like_json:
                title = enriched.get("title", "")
                text, metadata = _extract_json(data, response.encoding)
                kind = "json"
            elif "html" in content_type or not content_type or "text/" in content_type:
                title, text, metadata = _extract_html(data, response.encoding)
                if _needs_javascript(data, text):
                    try:
                        rendered_url, rendered = render_public_page(
                            url, timeout=max(timeout, 12), validate_url=_assert_public_url
                        )
                        rendered_title, rendered_text, rendered_metadata = _extract_html(rendered, "utf-8")
                        if len(rendered_text) > len(text):
                            url, title, text = rendered_url, rendered_title or title, rendered_text
                            metadata.update({key: value for key, value in rendered_metadata.items() if value})
                            metadata["javascript_rendered"] = True
                    except Exception as exc:
                        metadata["javascript_error"] = str(exc)[:300]
                kind = "html"
            else:
                raise ValueError(f"不支援的網頁內容類型：{content_type or 'unknown'}")
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if not metadata.get("modified_at") and response.headers.get("last-modified"):
                metadata["modified_at"] = response.headers.get("last-modified")
            if len(text) < 80:
                raise ValueError("網頁沒有足夠的可讀文字")
            enriched.update({
                "url": canonical_url(url),
                "title": title or enriched.get("title") or url,
                "full_text": text if max_chars is None else text[:max_chars],
                "content_chars": len(text),
                "fetch_status": "ok",
                "content_type": kind,
                **metadata,
            })
            with _CACHE_LOCK:
                _FETCH_CACHE[cache_key] = (time.monotonic() + 900, {
                    key: enriched[key] for key in enriched
                    if key not in {"queries", "citation_id", "search_rank", "relevance_score"}
                })
            break
        else:
            raise ValueError("重新導向次數過多")
    except Exception as exc:
        enriched.update({"full_text": "", "content_chars": 0, "fetch_status": "failed", "fetch_error": str(exc)[:300]})
    finally:
        session.close()
    return score_source_quality(enriched)


def _date_age_days(value: str) -> int | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            parsed = None
        if parsed is not None:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return max(0, (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).days)
        match = re.search(r"\b(19|20)\d{2}[-/.](\d{1,2})[-/.](\d{1,2})\b", raw)
        if not match:
            return None
        try:
            parsed = datetime.strptime(match.group(0).replace("/", "-").replace(".", "-"), "%Y-%m-%d")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0, (datetime.now(timezone.utc) - parsed.astimezone(timezone.utc)).days)


def score_source_quality(source: dict, corroboration_score: int | None = None) -> dict:
    """Score five distinct evidence qualities; the total is not a truth guarantee."""
    scored = dict(source)
    parts = urlsplit(scored.get("url", ""))
    host = (parts.hostname or "").lower()
    path = parts.path.lower()
    reasons: list[str] = []
    authority = 35
    if parts.scheme == "https":
        authority += 10
        reasons.append("HTTPS")
    if host.endswith((".gov", ".gov.tw", ".edu", ".edu.tw")):
        authority += 55
        reasons.append("政府／教育機構網域")
    elif host in _OFFICIAL_MARKET_HOSTS or scored.get("official_api"):
        authority += 55
        reasons.append("證券市場官方資料介面")
    elif host.endswith(".org"):
        authority += 20
        reasons.append("非營利組織網域")
    if scored.get("author") or scored.get("publisher"):
        authority += 10
        reasons.append("可辨識作者或發布機構")

    age = _date_age_days(scored.get("modified_at") or scored.get("published_at") or "")
    freshness = 45 if age is None else 100 if age <= 365 else 80 if age <= 1095 else 60 if age <= 3650 else 30
    reasons.append("未取得可解析發布日期" if age is None else f"內容約 {age} 天前發布／更新")

    originality = 35
    if any(token in path for token in ("report", "research", "publication", "docs", "press", ".pdf")):
        originality += 30
        reasons.append("疑似原始文件或正式發布頁")
    if scored.get("author"):
        originality += 15
    if host.endswith((".gov", ".gov.tw", ".edu", ".edu.tw")):
        originality += 25
    elif host in _OFFICIAL_MARKET_HOSTS or scored.get("official_api"):
        originality += 40

    content_quality = 15
    if scored.get("fetch_status") == "ok":
        content_quality += 40
        reasons.append("已成功讀取全文")
    else:
        reasons.append("只能使用搜尋摘要")
    content_chars = int(scored.get("content_chars") or 0)
    if content_chars >= 2000:
        content_quality += 25
        reasons.append("內容資訊量充足")
    elif content_chars >= 500:
        content_quality += 12
    if int(scored.get("table_count") or 0) > 0:
        content_quality += 8
        reasons.append("包含可辨識表格")
    if scored.get("ocr_pages"):
        reasons.append(f"已 OCR {int(scored['ocr_pages'])} 個掃描頁")
    elif scored.get("ocr_error"):
        content_quality -= 8
        reasons.append("掃描頁 OCR 降級：" + str(scored["ocr_error"])[:120])
    if scored.get("javascript_rendered"):
        reasons.append("已使用 JavaScript 渲染取得內容")
    elif scored.get("javascript_error"):
        reasons.append("JavaScript 渲染不可用：" + str(scored["javascript_error"])[:120])
    if not scored.get("title") or not scored.get("snippet"):
        content_quality -= 5

    corroboration = int(
        corroboration_score if corroboration_score is not None
        else scored.get("quality_dimensions", {}).get("corroboration", 40)
    )
    dimensions = {
        "authority": max(0, min(100, authority)),
        "freshness": max(0, min(100, freshness)),
        "originality": max(0, min(100, originality)),
        "content": max(0, min(100, content_quality)),
        "corroboration": max(0, min(100, corroboration)),
    }
    score = round(
        dimensions["authority"] * 0.30
        + dimensions["freshness"] * 0.15
        + dimensions["originality"] * 0.20
        + dimensions["content"] * 0.20
        + dimensions["corroboration"] * 0.15
    )
    label = "高" if score >= 75 else "中" if score >= 50 else "低"
    scored.update({
        "quality_score": score,
        "quality_label": label,
        "quality_dimensions": dimensions,
        "quality_reasons": reasons,
    })
    return scored


def score_sources_quality(sources: list[dict]) -> list[dict]:
    """Add cross-domain corroboration without treating duplicated wording as authority."""
    signatures = []
    for source in sources:
        text = " ".join((
            str(source.get("title") or ""), str(source.get("snippet") or ""),
            str(source.get("full_text") or "")[:6000],
        ))
        signatures.append({
            "tokens": _evidence_tokens(text),
            "facts": extract_facts(text),
            "host": (urlsplit(str(source.get("url") or "")).hostname or "").casefold(),
        })
    scored = []
    for index, source in enumerate(sources):
        corroborating_domains = set()
        current = signatures[index]
        for other_index, other in enumerate(signatures):
            if other_index == index or not other["host"] or other["host"] == current["host"]:
                continue
            union = current["tokens"] | other["tokens"]
            overlap = len(current["tokens"] & other["tokens"]) / max(1, len(union))
            facts_agree = bool(current["facts"] and current["facts"] & other["facts"])
            if overlap >= 0.08 or facts_agree:
                corroborating_domains.add(other["host"])
        corroboration = min(100, 20 + 25 * len(corroborating_domains))
        item = score_source_quality(source, corroboration)
        item["corroborating_domains"] = sorted(corroborating_domains)
        if corroborating_domains:
            item["quality_reasons"].append(f"有 {len(corroborating_domains)} 個獨立網域交叉呼應")
        scored.append(item)
    return scored


def _official_market_sources(queries: list[str]) -> list[dict]:
    """Seed time-sensitive Taiwan market research with first-party data."""
    joined = " ".join(str(query) for query in queries)
    if not re.search(r"台股|臺股|台灣股市|臺灣股市|加權指數|櫃買", joined, re.IGNORECASE):
        return []
    query_history = list(dict.fromkeys(str(query) for query in queries if str(query).strip()))
    return [
        {
            "title": "臺灣證券交易所／櫃買中心即時指數（官方）",
            "url": (
                "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?"
                "ex_ch=tse_t00.tw%7Cotc_o00.tw&json=1&delay=0"
            ),
            "snippet": "官方即時行情：發行量加權股價指數與櫃買指數的日期、時間、開高低、昨收及最新值。",
            "queries": query_history,
            "official_api": True,
            "preferred_source": True,
            "source_priority": 3,
        },
        {
            "title": "臺灣證券交易所市場成交資訊（官方 OpenAPI）",
            "url": "https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK",
            "snippet": "官方歷史市場成交資訊：日期、成交量、成交金額、成交筆數、加權指數及漲跌點數。",
            "queries": query_history,
            "official_api": True,
            "preferred_source": True,
            "source_priority": 2,
        },
        {
            "title": "證券櫃檯買賣中心櫃買指數（官方 OpenAPI）",
            "url": "https://www.tpex.org.tw/openapi/v1/tpex_index",
            "snippet": "官方櫃買指數歷史資料：日期、開盤、最高、最低、收盤及漲跌點數。",
            "queries": query_history,
            "official_api": True,
            "preferred_source": True,
            "source_priority": 2,
        },
    ]


def _search_result_allowed(source: dict, query: str) -> bool:
    """Reject unsafe and plainly off-topic search-engine noise before fetching."""
    text = " ".join((
        str(source.get("title") or ""),
        str(source.get("url") or ""),
        str(source.get("snippet") or ""),
    ))
    if _UNSAFE_RESULT_RE.search(text):
        return False
    query_tokens = _evidence_tokens(query)
    result_tokens = _evidence_tokens(text)
    overlap = len(query_tokens & result_tokens) / max(1, len(query_tokens))
    source["metadata_relevance"] = round(overlap, 4)
    return overlap >= 0.05


def _target_dates_from_queries(queries: list[str]) -> list[date]:
    """Return every explicit market date instead of collapsing mixed markets."""
    values: list[date] = []
    for query in queries:
        if not re.search(
            r"股市|股價|大盤|指數|台股|臺股|美股|日股|港股|market|stock|NASDAQ|NYSE|S&P|DOW",
            str(query),
            re.IGNORECASE,
        ):
            continue
        for raw in re.findall(r"\b20\d{2}-\d{2}-\d{2}\b", str(query)):
            try:
                parsed = datetime.strptime(raw, "%Y-%m-%d").date()
            except ValueError:
                continue
            if parsed not in values:
                values.append(parsed)
    return values


def _apply_temporal_eligibility(sources: list[dict], queries: list[str]) -> list[dict]:
    """Keep old market articles from being treated as evidence for today's move."""
    global_targets = _target_dates_from_queries(queries)
    if not global_targets:
        return sources
    values = []
    for source in sources:
        item = dict(source)
        targets = _target_dates_from_queries(list(item.get("queries") or [])) or global_targets
        markers: set[str] = set()
        for target in targets:
            roc_year = target.year - 1911
            markers.update({
                target.isoformat(), target.strftime("%Y/%m/%d"), target.strftime("%Y.%m.%d"),
                target.strftime("%Y%m%d"), f"{target.year}年{target.month}月{target.day}日",
                f"{roc_year}{target:%m%d}", f"{roc_year}年{target.month}月{target.day}日",
            })
        host = (urlsplit(str(item.get("url") or "")).hostname or "").casefold()
        # Use the article header, metadata and leading body as the publication
        # date signal. Sidebars and "latest stories" widgets often contain
        # today's date even when the article itself is months old.
        evidence = " ".join((
            str(item.get("title") or ""), str(item.get("snippet") or ""),
            str(item.get("full_text") or "")[:2500], str(item.get("published_at") or ""),
            str(item.get("modified_at") or ""),
        ))
        exact = any(marker in evidence for marker in markers)
        if exact:
            item["temporal_status"] = "exact_date"
        elif host in _OFFICIAL_MARKET_HOSTS or item.get("official_api"):
            item["temporal_status"] = "official_latest_available"
        else:
            item["temporal_status"] = "rejected_wrong_or_unknown_date"
            item["eligibility_rejection"] = (
                "內容無法確認屬於查詢日期 "
                + "、".join(target.isoformat() for target in targets)
                + "，不可用來解釋指定交易日行情"
            )
        values.append(item)
    return values


def search_web(query: str, max_results: int | None = None) -> list[dict]:
    cache_key = f"{query.strip().lower()}|{max_results}"
    with _CACHE_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return [dict(item) for item in cached[1]]
    persisted = _durable_search_cache_get(cache_key)
    if persisted is not None:
        with _CACHE_LOCK:
            _SEARCH_CACHE[cache_key] = (time.monotonic() + 300, [dict(item) for item in persisted])
        return persisted
    results = DDGS(timeout=15).text(query, region="tw-tzh", safesearch="on", max_results=max_results)
    sources = []
    for item in results or []:
        url = item.get("href") or item.get("url")
        if not url:
            continue
        source = {
            "title": item.get("title") or url,
            "url": canonical_url(url),
            "snippet": item.get("body") or item.get("snippet") or "",
            "queries": [query],
        }
        if _search_result_allowed(source, query):
            sources.append(source)
    with _CACHE_LOCK:
        _SEARCH_CACHE[cache_key] = (time.monotonic() + 300, [dict(item) for item in sources])
    _durable_search_cache_put(cache_key, sources)
    return sources


def plan_web_queries(prompt: str, mode: str = "quick") -> list[str]:
    """Deterministically expand a user question so ordinary chat is multi-query too."""
    base = re.sub(r"\s+", " ", str(prompt)).strip()[:240]
    if not base:
        return []
    exact_terms = list(dict.fromkeys(
        re.findall(r"[A-Za-z][A-Za-z0-9_.+-]{2,}|[A-Z]{2,}\d+[A-Z0-9-]*", base)
    ))[:6]
    now = datetime.now().astimezone()
    year = str(now.year)
    date_value = now.date().isoformat()
    relative_time = bool(re.search(
        r"今天|今日|現在|目前|即時|本日|昨天|昨日|前一交易日|本週|這週|"
        r"this week|today|current|yesterday",
        base,
        re.IGNORECASE,
    ))
    finance = bool(re.search(r"股市|股價|大盤|指數|台股|美股|日股|港股|盤中|收盤|market|stock", base, re.IGNORECASE))
    if relative_time and finance:
        us_scope = bool(_US_MARKET_RE.search(base))
        taiwan_scope = bool(_TW_MARKET_RE.search(base))
        yesterday_requested = bool(re.search(r"昨天|昨日|前一交易日|yesterday", base, re.IGNORECASE))
        previous_day = now.date() - timedelta(days=1)
        while previous_day.weekday() >= 5:
            previous_day -= timedelta(days=1)
        us_date = previous_day.isoformat() if yesterday_requested else date_value
        roc_date = f"{now.year - 1911}{now:%m%d}"
        if us_scope and taiwan_scope:
            candidates = [
                f"{us_date} 美股 道瓊 標普500 那斯達克 收盤 漲跌",
                f"{us_date} S&P 500 Nasdaq Composite Dow Jones close market summary",
                f"{date_value} 台股 加權指數 櫃買 盤中 收盤 官方 {roc_date}",
                f"{date_value} 台股 成交量 類股 強弱 法人買賣超",
                f"{us_date} 美股 收盤 原因 科技股 利率 債券 殖利率",
                f"{us_date} 美股 對 {date_value} 台股 影響 匯率 風險",
            ]
        elif us_scope:
            candidates = [
                f"{us_date} 美股 道瓊 標普500 那斯達克 收盤 漲跌",
                f"{us_date} S&P 500 Nasdaq Composite Dow Jones close market summary",
                f"{us_date} 美股 收盤 原因 科技股 利率 債券 殖利率",
            ]
        elif taiwan_scope:
            candidates = [
                f"{date_value} 台股 加權指數 櫃買 盤中 收盤 官方 {roc_date}",
                f"{date_value} 台股 成交量 類股 強弱 法人買賣超",
                f"{date_value} 台股 盤勢 原因 國際市場 匯率 利率 新聞",
            ]
        else:
            candidates = [
                f"{base} 查詢日期 {date_value}",
                f"{date_value} 台灣股市 加權指數 櫃買 盤中 收盤 官方 {roc_date}",
                f"{date_value} 全球主要股市 指數 盤中 收盤 原始資料",
            ]
    else:
        candidates = [
            f"{base} {date_value}" if relative_time else base,
            f"{base} 官方 原始資料",
            f"{base} {year} 最新資料",
        ]
    if mode == "deep":
        if finance and not (_US_MARKET_RE.search(base) and _TW_MARKET_RE.search(base)):
            market_scope = (
                "台灣股市 台股"
                if re.search(r"台股|臺股|台灣股市|臺灣股市", base)
                else base
            )
            candidates.extend([
                f"{market_scope} {date_value} 成交量 類股 強弱 法人買賣超",
                f"{market_scope} {date_value} 盤勢 原因 國際市場 匯率 利率 新聞",
                f"{market_scope} {date_value} 風險 後續觀察",
            ])
        else:
            candidates.extend([
                f"{base} 研究報告 統計",
                f"{base} 限制 風險 爭議",
            ])
        if exact_terms:
            candidates.append(" ".join(exact_terms) + " official documentation report")
    limit = 3 if mode == "quick" else 6
    return list(dict.fromkeys(item.strip() for item in candidates if item.strip()))[:limit]


def requested_market_facets(prompt: str) -> set[str]:
    value = str(prompt or "")
    facets: set[str] = set()
    if _US_MARKET_RE.search(value):
        facets.add("us_market")
    if _TW_MARKET_RE.search(value):
        facets.add("tw_market")
    return facets


def market_source_coverage(prompt: str, sources: list[dict]) -> dict:
    """Audit that mixed-market answers have evidence for every requested leg."""
    required = requested_market_facets(prompt)
    covered: set[str] = set()
    us_hosts = (
        "nasdaq.com", "nyse.com", "spglobal.com", "dowjones.com", "reuters.com",
        "bloomberg.com", "finance.yahoo.com", "marketwatch.com",
    )
    for source in sources:
        host = (urlsplit(str(source.get("url") or "")).hostname or "").casefold()
        evidence = " ".join((
            str(source.get("title") or ""), str(source.get("snippet") or ""),
            str(source.get("full_text") or "")[:5000],
        ))
        if _TW_MARKET_RE.search(evidence) or host.endswith(("twse.com.tw", "tpex.org.tw")):
            covered.add("tw_market")
        if _US_MARKET_RE.search(evidence) or host.endswith(us_hosts):
            covered.add("us_market")
    return {
        "required": sorted(required),
        "covered": sorted(required & covered),
        "missing": sorted(required - covered),
        "complete": not (required - covered),
    }


def market_gap_queries(prompt: str, missing: list[str] | set[str]) -> list[str]:
    """Build focused retries for requested market legs with no adopted evidence."""
    wanted = set(missing)
    candidates = plan_web_queries(prompt, "deep")
    selected: list[str] = []
    for query in candidates:
        if "us_market" in wanted and _US_MARKET_RE.search(query):
            selected.append(query)
        if "tw_market" in wanted and _TW_MARKET_RE.search(query):
            selected.append(query)
    return list(dict.fromkeys(selected))[:4]


def _diverse_sources(sources: list[dict], limit: int) -> list[dict]:
    selected: list[dict] = []
    domain_counts: dict[str, int] = {}
    for source in sources:
        host = (urlsplit(str(source.get("url") or "")).hostname or "").casefold()
        if domain_counts.get(host, 0) >= 2:
            continue
        selected.append(source)
        domain_counts[host] = domain_counts.get(host, 0) + 1
        if len(selected) >= limit:
            return selected
    for source in sources:
        if source not in selected:
            selected.append(source)
            if len(selected) >= limit:
                break
    return selected


def merge_sources(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Merge by canonical URL and preserve a source's first assigned citation ID."""
    merged = [dict(item) for item in existing]
    by_url = {canonical_url(item["url"]): item for item in merged if item.get("url")}
    next_id = max((int(item.get("citation_id", 0)) for item in merged), default=0) + 1
    for raw in incoming:
        item = dict(raw)
        key = canonical_url(item["url"])
        item["url"] = key
        if key in by_url:
            current = by_url[key]
            current_queries = list(current.get("queries", []))
            current["queries"] = current_queries + [q for q in item.get("queries", []) if q not in current_queries]
            for field, value in item.items():
                if field not in {"citation_id", "url", "queries"} and value not in (None, "", []):
                    current[field] = value
            continue
        item["citation_id"] = next_id
        next_id += 1
        merged.append(item)
        by_url[key] = item
    return merged


def enrich_sources(
    sources: list[dict],
    workers: int = 8,
    cancelled=lambda: False,
    report=lambda _text: None,
) -> list[dict]:
    if not sources:
        return []
    completed = {}
    pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(sources))))
    try:
        futures = {pool.submit(fetch_source, source): index for index, source in enumerate(sources)}
        for future in as_completed(futures):
            if cancelled():
                for pending in futures:
                    pending.cancel()
                raise ChatJobCancelled()
            completed[futures[future]] = future.result()
            emit_progress(
                report,
                "讀取網頁全文",
                15 + int(15 * len(completed) / max(1, len(sources))),
                f"已讀取 {len(completed)}/{len(sources)} 個優先來源",
            )
    finally:
        pool.shutdown(wait=not cancelled(), cancel_futures=True)
    return [completed[index] for index in range(len(sources))]


def _rank_sources(sources: list[dict], queries: list[str]) -> list[dict]:
    query_tokens = _evidence_tokens(" ".join(queries))
    ranked = []
    for source in sources:
        scored = score_source_quality({**source, "fetch_status": source.get("fetch_status", "metadata_only")})
        metadata_tokens = _evidence_tokens(f"{scored.get('title', '')} {scored.get('snippet', '')}")
        relevance = len(query_tokens & metadata_tokens) / max(1, len(query_tokens))
        scored["relevance_score"] = round(relevance, 3)
        ranked.append(scored)
    ranked.sort(
        key=lambda item: (
            bool(item.get("preferred_source")),
            int(item.get("source_priority") or 0),
            item.get("relevance_score", 0),
            item.get("quality_score", 0),
        ),
        reverse=True,
    )
    for index, item in enumerate(ranked, 1):
        item["search_rank"] = index
    return ranked


def research_web(
    queries: list[str],
    existing: list[dict] | None = None,
    *,
    mode: str = "deep",
    cancelled=lambda: False,
    report=lambda _text: None,
) -> tuple[list[dict], dict]:
    clean_queries = []
    for query in queries:
        normalized = re.sub(r"\s+", " ", str(query)).strip()
        if normalized and normalized not in clean_queries:
            clean_queries.append(normalized)
    if not clean_queries:
        raise ValueError("研究計畫至少需要一組搜尋查詢")
    if mode not in {"quick", "deep"}:
        raise ValueError(f"未知的網路研究模式：{mode}")
    query_plan_generated = len(clean_queries) == 1
    if query_plan_generated:
        clean_queries = plan_web_queries(clean_queries[0], mode)
    research_cache_key = _research_cache_key(clean_queries, mode)
    cached_research = _research_cache_get(research_cache_key)
    if cached_research is not None:
        cached_sources, cached_plan = cached_research
        merged = merge_sources(existing or [], cached_sources)
        conflicts = detect_source_conflicts(merged)
        plan = {
            **cached_plan,
            "queries": clean_queries,
            "query_plan_generated": query_plan_generated,
            "cache_hit": True,
            "source_conflicts": conflicts,
        }
        original_prompt = queries[0] if len(queries) == 1 else " ".join(queries)
        plan["market_coverage"] = market_source_coverage(original_prompt, merged)
        emit_progress(report, "重用研究快取", 31, f"已載入 {len(cached_sources)} 個經驗證來源")
        return merged, plan
    discovered = _official_market_sources(clean_queries)
    errors = []
    emit_progress(
        report,
        "搜尋網路",
        10,
        f"{('快速查詢' if mode == 'quick' else '深度研究')}，執行 {len(clean_queries)} 組查詢",
    )
    with ThreadPoolExecutor(max_workers=min(3, len(clean_queries))) as search_pool:
        futures = {search_pool.submit(search_web, query, None): query for query in clean_queries}
        for future in as_completed(futures):
            if cancelled():
                raise ChatJobCancelled()
            query = futures[future]
            try:
                discovered.extend(future.result())
            except Exception as exc:
                errors.append({"query": query, "error": str(exc)})
    # Assign permanent citation IDs before chunk IDs are produced. Otherwise an
    # existing chat catalog could renumber a newly created S1-C1 chunk on merge.
    before_fetch = merge_sources(existing or [], discovered)
    ranked = _rank_sources(before_fetch, clean_queries)
    fetch_limit = 8 if mode == "quick" else 24
    selected = _diverse_sources(ranked, fetch_limit)
    emit_progress(
        report,
        "篩選網路來源",
        15,
        f"找到 {len(before_fetch)} 個不重複來源，優先讀取 {len(selected)} 個全文",
    )
    enriched = _apply_temporal_eligibility(
        score_sources_quality(
            enrich_sources(selected, cancelled=cancelled, report=report)
        ),
        clean_queries,
    )
    emit_progress(report, "排序網頁證據", 31, "全文分段、BM25 排序及語意 RRF 融合")
    ranked_evidence, evidence_audit = rank_web_evidence(
        enriched,
        clean_queries,
        mode=mode,
        cancelled=cancelled,
    )
    adopted = [item for item in ranked_evidence if item.get("adoption_status") == "adopted"]
    adopted.sort(
        key=lambda item: (
            bool(item.get("preferred_source")),
            int(item.get("source_priority") or 0),
            int(item.get("quality_score") or 0),
            float(item.get("evidence_score") or 0),
        ),
        reverse=True,
    )
    # Permanent citation numbers belong only to evidence that can actually be
    # cited. Search-engine candidates and rejected pages remain in the audit
    # counts, not in the conversation source ledger or the model context.
    merged = merge_sources(existing or [], adopted)
    merged.sort(key=lambda item: int(item.get("citation_id") or 10**9))
    conflicts = detect_source_conflicts(merged)
    conflicted_ids = {
        value for item in conflicts for value in (item.get("left_source"), item.get("right_source"))
        if isinstance(value, int)
    }
    for item in merged:
        item["conflict_status"] = "review" if item.get("citation_id") in conflicted_ids else "clear"
    plan = {
        "mode": mode,
        "queries": clean_queries,
        "query_plan_generated": query_plan_generated,
        "discovered": len(discovered),
        "unique_sources": max(0, len(merged) - len(existing or [])),
        "candidate_sources": len(before_fetch),
        "adopted_sources": len(adopted),
        "rejected_or_unread_sources": max(0, len(before_fetch) - len(adopted)),
        "full_text_ok": sum(1 for item in enriched if item.get("fetch_status") == "ok"),
        "full_text_attempted": len(selected),
        "metadata_only": max(0, len(before_fetch) - len(selected)),
        "candidate_discovery_unbounded": True,
        "permanent_registry_policy": "adopted_evidence_only",
        "evidence_full_text_batch": fetch_limit,
        "web_evidence": evidence_audit,
        "source_conflicts": conflicts,
        "source_diversity": {
            "domains": len({urlsplit(str(item.get("url") or "")).hostname for item in enriched}),
            "fetched_sources": len(enriched),
        },
        "note": "搜尋候選數不設來源目錄上限；只有通過全文、日期、相關性與品質門檻的證據會取得永久引用編號並送入模型。",
        "errors": errors,
    }
    original_prompt = queries[0] if len(queries) == 1 else " ".join(queries)
    plan["market_coverage"] = market_source_coverage(original_prompt, merged)
    plan["cache_hit"] = False
    _research_cache_put(research_cache_key, adopted, plan)
    return merged, plan


def sources_as_context(
    sources: list[dict],
    max_text_per_source: int = 5000,
    max_total_chars: int = 60000,
) -> str:
    sections = []
    total_chars = 0
    ordered = sorted(
        enumerate(sources, 1),
        key=lambda pair: (
            pair[1].get("adoption_status") == "adopted",
            pair[1].get("evidence_score", 0),
            pair[1].get("quality_dimensions", {}).get("freshness", 0),
            pair[1].get("fetch_status") == "ok",
            pair[1].get("relevance_score", 0),
            pair[1].get("quality_score", 0),
        ),
        reverse=True,
    )
    for fallback_index, source in ordered:
        # Legacy callers have no adoption field; explicit decisions are strict.
        if source.get("adoption_status") and source.get("adoption_status") != "adopted":
            continue
        citation_id = source.get("citation_id", fallback_index)
        if not isinstance(citation_id, int) or isinstance(citation_id, bool) or citation_id <= 0:
            continue
        selected_chunks = source.get("evidence_chunks") or []
        if selected_chunks:
            evidence = "\n".join(
                f"{chunk.get('chunk_id', '')}：{chunk.get('text', '')}" for chunk in selected_chunks
            )
        else:
            evidence = source.get("full_text") or source.get("snippet") or ""
        section = (
            f"[S{citation_id}] 標題：{source['title']}\n"
            f"網址：{source['url']}\n"
            f"品質：{source.get('quality_label', '未評分')}（{source.get('quality_score', 'N/A')}）\n"
            f"證據排序：{source.get('evidence_score', 'N/A')}\n"
            f"矛盾狀態：{source.get('conflict_status', 'clear')}\n"
            f"查詢：{'；'.join(source.get('queries', []))}\n"
            f"內容：{evidence[:max_text_per_source]}"
        )
        if sections and total_chars + len(section) > max_total_chars:
            continue
        sections.append(section)
        total_chars += len(section)
    return "\n\n".join(sections)


def _evidence_tokens(text: str) -> set[str]:
    cleaned = _WEB_CITATION_GROUP.sub("", text.lower())
    latin = set(re.findall(r"[a-z0-9][a-z0-9_.%/-]{1,}", cleaned))
    chinese = re.sub(r"[^\u3400-\u9fff]", "", cleaned)
    return latin | {chinese[index:index + 2] for index in range(max(0, len(chinese) - 1))}


def _normalized_facts(text: str) -> set[str]:
    """Normalize presentation-only number/date differences before fact checks.

    Search pages and model prose commonly express the same value as
    ``46,128.47``/``46128.47`` or ``2026-08-31``/``20260831``.  Treating those
    spellings as different facts caused correct, cited answers to be deleted by
    the post-generation verifier.
    """
    value = str(text)
    value = re.sub(r"(?<=\d)[,，](?=\d{3}(?:\D|$))", "", value)

    def canonical_date(match: re.Match) -> str:
        year, month, day = (int(item) for item in match.groups())
        return f"{year:04d}{month:02d}{day:02d}"

    value = re.sub(
        r"(?<!\d)(\d{4})\s*(?:[/-]|\u5e74)\s*(\d{1,2})\s*(?:[/-]|\u6708)\s*(\d{1,2})\s*(?:\u65e5)?(?!\d)",
        canonical_date,
        value,
    )
    return extract_facts(value)


def _decimal_fact(value: str) -> Decimal | None:
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:%|％)?", str(value))
    if not match:
        return None
    try:
        return Decimal(match.group(1))
    except InvalidOperation:
        return None


_COMPARISON_CUE_RE = re.compile(
    r"(?:最新|目前|現值|成交|收盤|昨收|昨日收盤|前值|基準|上期|去年|"
    r"latest|current|previous|prior|baseline|change)",
    re.IGNORECASE,
)


def _derived_numeric_facts(evidence_facts: set[str], evidence_text: str = "") -> set[str]:
    """Return simple, auditable arithmetic values derivable from evidence.

    Pairwise absolute differences are admitted for compact evidence. Percentage
    changes are more constrained: both values must occur in the same short
    comparison-bearing evidence unit and have comparable magnitudes. This
    covers auditable latest-versus-previous calculations without accepting an
    arbitrary percentage merely because a long page contains many numbers.
    """
    numbers = list(dict.fromkeys(
        number for item in evidence_facts
        if (number := _decimal_fact(item)) is not None
        and abs(number) < Decimal("1000000000000")
    ))
    # A page may contain thousands of table values.  Derived arithmetic is only
    # useful for the compact, selected evidence window and remains bounded.
    numbers = numbers[:80]
    derived: set[str] = set()
    for index, left in enumerate(numbers):
        for right in numbers[index + 1:]:
            difference = abs(left - right)
            if difference == 0:
                continue
            derived.add(format(difference.normalize(), "f"))

    comparison_units = [
        item.strip()
        for item in re.split(r"\n+|(?<=[。！？!?])", str(evidence_text or ""))
        if item.strip() and len(item) <= 1200 and _COMPARISON_CUE_RE.search(item)
    ]
    for unit in comparison_units[:40]:
        unit_numbers = list(dict.fromkeys(
            number
            for item in _normalized_facts(unit)
            if not _fact_unit(item)
            and (number := _decimal_fact(item)) is not None
            and Decimal("0.000001") <= abs(number) < Decimal("100000000")
        ))[:24]
        for index, left in enumerate(unit_numbers):
            for right in unit_numbers[index + 1:]:
                smaller = min(abs(left), abs(right))
                larger = max(abs(left), abs(right))
                if smaller == 0 or larger / smaller > Decimal("2"):
                    continue
                difference = abs(left - right)
                for denominator in (abs(left), abs(right)):
                    percentage = difference / denominator * Decimal("100")
                    if percentage == 0 or percentage > Decimal("50"):
                        continue
                    for places in (Decimal("0.01"), Decimal("0.001")):
                        rounded = percentage.quantize(places, rounding=ROUND_HALF_UP)
                        derived.add(format(rounded.normalize(), "f"))
    return derived


def _fact_unit(value: str) -> str:
    match = re.search(
        r"(%|％|tb/s|gb/s|mb/s|tb|gb|mb|kb|ghz|mhz|kw|w|v|a|"
        r"毫秒|秒|分鐘|小時|天|筆|個|次|年|月|日)$",
        str(value),
        re.IGNORECASE,
    )
    return match.group(1).casefold() if match else ""


def _sentences(text: str) -> list[str]:
    group_pattern = r"\[(?=[^\]]*\bS\d+\b)[^\]]+\]"
    # Headings organize an answer but are not independently verifiable claims.
    # Counting them as uncited sentences caused the repair loop to preserve an
    # empty outline after every factual bullet had been removed.
    source_lines = str(text).splitlines()
    structural_indexes: set[int] = set()
    for index, line in enumerate(source_lines):
        following = index + 1
        while following < len(source_lines) and not source_lines[following].strip():
            following += 1
        # Markdown table headers name fields but do not assert facts. Their
        # rows are checked independently and must carry a usable citation.
        if (
            "|" in line
            and following < len(source_lines)
            and _TABLE_SEPARATOR_RE.fullmatch(source_lines[following].strip())
        ):
            structural_indexes.add(index)
    text = "\n".join(
        line for index, line in enumerate(source_lines)
        if index not in structural_indexes
        and not re.match(r"^\s*#{1,6}\s+", line)
        and not re.fullmatch(
            r"\s*(?:(?:\d+[.)、]\s*)?\*{1,2}[^\u3002！？!?]{2,100}[:：]\*{1,2}|"
            r"\d+[.)、]\s*[^\u3002！？!?]{2,100}[:：])\s*",
            line,
        )
        and not _DANGLING_LABEL_RE.fullmatch(line.strip())
        and not re.fullmatch(r"\s*[-|: ]+\s*", line)
    )
    text = re.sub(rf"([。！？!?])\s*((?:{group_pattern})+)", r"\2\1", text, flags=re.IGNORECASE)
    parts = re.split(r"(?<=[。！？!?])|(?<=\.)\s+|\n+", text)
    return [part.strip(" \t-*#") for part in parts if len(part.strip(" \t-*#")) >= 8]


def inherit_scoped_citations(text: str) -> tuple[str, int]:
    """Attach a heading citation to uncited descendant claims.

    Local models often write ``#### 市場指數 [S1]`` followed by uncited table
    rows.  The intended source scope is unambiguous, but a sentence-level
    verifier otherwise deletes every row.  This normalizer only attaches the
    nearest heading citation; the resulting claims still pass through the full
    evidence and fact validator, so inheritance never makes a bad claim valid.
    """
    lines = str(text or "").splitlines()
    heading_scopes: dict[int, str] = {}
    list_scopes: dict[int, str] = {}
    inherited = 0
    result: list[str] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        heading = re.match(r"^\s*(#{1,6})\s+", line)
        groups = _WEB_CITATION_GROUP.findall(line)
        if heading:
            list_scopes.clear()
            level = len(heading.group(1))
            heading_scopes = {
                current_level: group
                for current_level, group in heading_scopes.items()
                if current_level < level
            }
            if groups:
                heading_scopes[level] = groups[-1]
            result.append(line)
            continue

        list_item = re.match(r"^(\s*)(?:[-*+]\s+|\d+[.)、]\s*)", line)
        indent = len(list_item.group(1).expandtabs(4)) if list_item else len(line) - len(line.lstrip())
        if list_item:
            # A citation-bearing list label ending in a colon scopes only its
            # more deeply indented descendants. This covers the common local-
            # model form ``* **指數表現** [S2]：`` followed by child
            # bullets without allowing a source to leak into sibling topics.
            list_scopes = {
                current_indent: group
                for current_indent, group in list_scopes.items()
                if current_indent < indent
            }
            label_without_citation = _WEB_CITATION_GROUP.sub("", stripped)
            label_without_citation = re.sub(r"[*_`]", "", label_without_citation).strip()
            if groups and re.search(r"[:：]\s*$", label_without_citation):
                list_scopes[indent] = groups[-1]
        elif (
            stripped
            and not (stripped.startswith("|") and stripped.endswith("|"))
            and not _TABLE_SEPARATOR_RE.fullmatch(stripped)
        ):
            list_scopes.clear()

        # A model may put one citation after the final sentence of a paragraph
        # while intending it to cover the whole line. Expand that scope before
        # sentence-level verification; unsupported earlier sentences will
        # still be rejected by their evidence relation.
        if groups and not (stripped.startswith("|") and stripped.endswith("|")):
            scope_group = groups[-1]
            fragments = [
                match.group(0)
                for match in re.finditer(r".+?(?:[。！？!?]|$)", line)
                if match.group(0)
            ]
            if len(fragments) > 1:
                updated_fragments = []
                for fragment in fragments:
                    if _WEB_CITATION_GROUP.search(fragment) or not _sentences(fragment):
                        updated_fragments.append(fragment)
                        continue
                    punctuation = re.search(r"([。！？.!?])\s*$", fragment)
                    if punctuation:
                        position = punctuation.start(1)
                        fragment = (
                            fragment[:position].rstrip()
                            + f" {scope_group}"
                            + fragment[position:]
                        )
                    else:
                        fragment = fragment.rstrip() + f" {scope_group}"
                    updated_fragments.append(fragment)
                    inherited += 1
                line = "".join(updated_fragments)
                groups = _WEB_CITATION_GROUP.findall(line)

        descendant_scopes = {
            current_indent: group
            for current_indent, group in list_scopes.items()
            if current_indent < indent
        }
        scope = (
            descendant_scopes[max(descendant_scopes)]
            if descendant_scopes
            else heading_scopes[max(heading_scopes)] if heading_scopes else ""
        )
        following = index + 1
        while following < len(lines) and not lines[following].strip():
            following += 1
        table_header = (
            "|" in line
            and following < len(lines)
            and _TABLE_SEPARATOR_RE.fullmatch(lines[following].strip())
        )
        structural = (
            not stripped
            or table_header
            or bool(_TABLE_SEPARATOR_RE.fullmatch(stripped))
            or bool(re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", line))
            or bool(_DANGLING_LABEL_RE.fullmatch(stripped))
        )
        if not scope or groups or structural or not _sentences(line):
            result.append(line)
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            updated = line.rstrip()
            updated = updated[:-1].rstrip() + f" {scope} |"
        else:
            punctuation = re.search(r"([。！？.!?])\s*$", line)
            if punctuation:
                position = punctuation.start(1)
                updated = line[:position].rstrip() + f" {scope}" + line[position:]
            else:
                updated = line.rstrip() + f" {scope}"
        result.append(updated)
        inherited += 1
    return "\n".join(result), inherited


_NEGATION_RE = re.compile(
    r"(?:不支援|不得|禁止|無法|尚未|未能|未|沒有|不|\bnot\b|\bno\b|\bnever\b|\bwithout\b)",
    re.IGNORECASE,
)


def _most_relevant_evidence_unit(claim_tokens: set[str], evidence: str) -> str:
    units = [
        unit.strip()
        for unit in re.split(r"\n+|(?<=[。！？!?])", str(evidence or ""))
        if unit.strip()
    ]
    if not units:
        return str(evidence or "")
    return max(
        units[:500],
        key=lambda unit: (
            len(claim_tokens & _evidence_tokens(unit)) / max(1, len(claim_tokens)),
            len(claim_tokens & _evidence_tokens(unit)),
        ),
    )


def _claim_relation(claim: str, evidence: str, semantic_score: float = 0.0) -> dict:
    claim_tokens = _evidence_tokens(claim)
    evidence_tokens = _evidence_tokens(evidence)
    overlap = len(claim_tokens & evidence_tokens) / max(1, len(claim_tokens))
    claim_facts = _normalized_facts(claim)
    evidence_facts = _normalized_facts(evidence)
    derived_facts = _derived_numeric_facts(evidence_facts, evidence)
    fact_mismatches = []
    for item in claim_facts - evidence_facts:
        number = _decimal_fact(item)
        canonical = format(number.normalize(), "f") if number is not None else item
        if canonical not in derived_facts:
            fact_mismatches.append(item)
    fact_mismatches.sort()
    relevant_evidence = _most_relevant_evidence_unit(claim_tokens, evidence)
    negation_mismatch = (
        bool(_NEGATION_RE.search(claim))
        != bool(_NEGATION_RE.search(relevant_evidence))
    )
    # A missing fact is insufficient evidence, not automatically a
    # contradiction.  Mark a numeric conflict only when the evidence contains
    # a different value with the same explicit unit (20% vs 80%, 5秒 vs 1秒).
    evidence_units = {_fact_unit(item) for item in evidence_facts if _fact_unit(item)}
    unit_conflict = any(_fact_unit(item) in evidence_units for item in fact_mismatches if _fact_unit(item))
    contradiction = unit_conflict or (overlap >= 0.28 and negation_mismatch)
    entailment = max(overlap, semantic_score)
    # Complete numeric/date coverage is strong evidence even when terse API
    # field names yield fewer lexical bigrams than natural-language prose.
    arithmetic_expression = bool(
        len(claim_facts) >= 2 and re.search(r"(?:=|\+|-|×|÷|\*|/)", claim)
    )
    minimum_entailment = 0.0 if arithmetic_expression else 0.12 if claim_facts else 0.20
    supported = entailment >= minimum_entailment and not fact_mismatches and not contradiction
    return {
        "overlap": round(overlap, 3),
        "semantic_score": round(semantic_score, 3),
        "entailment_score": round(entailment, 3),
        "fact_mismatches": fact_mismatches,
        "negation_mismatch": negation_mismatch,
        "relation": "contradiction" if contradiction else "entailed" if supported else "insufficient",
        "supported": supported,
    }


def validate_citations(
    text: str,
    sources: list[dict],
    embedding_service=None,
    cancelled=lambda: False,
) -> dict:
    """Audit claims with hybrid semantic entailment, fact and contradiction checks."""
    source_map = {
        citation_id: item
        for index, item in enumerate(sources, 1)
        for citation_id in [item.get("citation_id", index)]
        if isinstance(citation_id, int) and not isinstance(citation_id, bool) and citation_id > 0
    }
    sentences = [
        sentence for sentence in _sentences(text)
        if not re.search(
            r"^(?:目前取得的公開資料不足以對|為避免把不同日期或市場|"
            r"為避免加入未經來源支持的內容|請補充更精確的市場|"
            r"請指定要查詢的市場|現有公開來源不足以支持|"
            r"本次(?:檢索|已採用的來源).{0,30}(?:未取得|未涵蓋))",
            sentence,
        )
    ]
    semantic_status = "disabled"
    semantic_error = ""
    claim_vectors: dict[str, list[float]] = {}
    evidence_vectors: dict[int, list[list[float]]] = {}
    auto_embedding = embedding_service is None
    service = None if embedding_service is False else embedding_service
    if auto_embedding:
        try:
            from .web_retrieval import _configured_embedding_service
            service = _configured_embedding_service()
        except Exception:
            service = None
    evidence_by_id: dict[int, str] = {}
    evidence_units_by_id: dict[int, list[str]] = {}
    try:
        semantic_unit_chars = max(
            400, min(4000, int(os.getenv("LOCAL_EMBEDDING_MAX_CHARS", "1200")))
        )
    except ValueError:
        semantic_unit_chars = 1200
    for citation_id, source in source_map.items():
        chunks = source.get("evidence_chunks") or []
        selected_text = " ".join(str(item.get("text", "")) for item in chunks)
        prefix = " ".join((str(source.get("title", "")), str(source.get("snippet", "")))).strip()
        units = [
            " ".join((prefix, str(item.get("text", "")))).strip()[:semantic_unit_chars]
            for item in chunks
            if str(item.get("text", "")).strip()
        ]
        if not units:
            fallback_text = " ".join((
                prefix,
                str(source.get("full_text", "")),
            )).strip()
            units = [
                fallback_text[start:start + semantic_unit_chars]
                for start in range(0, min(len(fallback_text), semantic_unit_chars * 4), semantic_unit_chars)
                if fallback_text[start:start + semantic_unit_chars].strip()
            ]
        evidence_units_by_id[citation_id] = units
        evidence_by_id[citation_id] = " ".join((
            str(source.get("title", "")), str(source.get("snippet", "")),
            selected_text or str(source.get("full_text", "")),
        ))[:12000]
    if service is not None and sentences and evidence_by_id:
        try:
            claim_values, _claim_audit = service.embed_many(
                sentences, input_kind="query", cancelled=cancelled
            )
            evidence_items = [
                (citation_id, unit)
                for citation_id, units in evidence_units_by_id.items()
                for unit in units
            ]
            evidence_values, _evidence_audit = service.embed_many(
                [unit for _citation_id, unit in evidence_items],
                input_kind="text",
                cancelled=cancelled,
            )
            claim_vectors = dict(zip(sentences, claim_values))
            for (citation_id, _unit), vector in zip(evidence_items, evidence_values):
                evidence_vectors.setdefault(citation_id, []).append(vector)
            semantic_status = "ready"
        except Exception as exc:
            if cancelled():
                raise ChatJobCancelled()
            semantic_status = "fallback_lexical"
            semantic_error = f"{type(exc).__name__}: {exc}"[:300]

    details = []
    for sentence in sentences:
        ids = list(dict.fromkeys(
            int(value)
            for group in _WEB_CITATION_GROUP.findall(sentence)
            for value in re.findall(r"\bS(\d+)\b", group, re.IGNORECASE)
        ))
        invalid = [value for value in ids if value not in source_map]
        support = []
        cited_evidence = []
        cited_semantic_scores = []
        for citation_id in ids:
            source = source_map.get(citation_id)
            if not source:
                continue
            quality_accepted = source.get("adoption_status") in (None, "", "adopted")
            evidence = evidence_by_id.get(citation_id, "")
            if quality_accepted and evidence:
                cited_evidence.append(evidence)
            semantic_score = 0.0
            if sentence in claim_vectors and citation_id in evidence_vectors:
                from .web_retrieval import _cosine
                semantic_score = max(
                    [0.0] + [
                        _cosine(claim_vectors[sentence], vector)
                        for vector in evidence_vectors[citation_id]
                    ]
                )
            cited_semantic_scores.append(semantic_score)
            relation = _claim_relation(sentence, evidence, semantic_score)
            support.append({
                "citation_id": citation_id,
                "quality_accepted": quality_accepted,
                "adoption_status": source.get("adoption_status") or "legacy",
                **relation,
                "supported": quality_accepted and relation["supported"],
            })
        # A sentence may intentionally combine facts from more than one cited
        # source.  Validate the union as well as retaining per-source details;
        # otherwise each source is incorrectly required to contain every fact.
        combined_support = _claim_relation(
            sentence,
            " ".join(cited_evidence),
            max(cited_semantic_scores, default=0.0),
        ) if cited_evidence else {
            "relation": "insufficient", "supported": False,
            "fact_mismatches": [], "entailment_score": 0.0,
        }
        status = "ok" if (
            ids and not invalid and support
            and combined_support["supported"]
            and all(item["quality_accepted"] for item in support)
        ) else "invalid"
        if not ids:
            status = "uncited"
        details.append({
            "sentence": sentence,
            "citations": ids,
            "invalid_ids": invalid,
            "support": support,
            "combined_support": combined_support,
            "status": status,
        })
    return {
        "checked_sentences": len(details),
        "supported_sentences": sum(1 for item in details if item["status"] == "ok"),
        "uncited_sentences": sum(1 for item in details if item["status"] == "uncited"),
        "invalid_sentences": sum(1 for item in details if item["status"] == "invalid"),
        "quality_rejected_citations": sum(
            1
            for item in details
            for support in item["support"]
            if not support.get("quality_accepted", True)
        ),
        "contradicted_sentences": sum(
            1 for item in details
            if item.get("combined_support", {}).get("relation") == "contradiction"
        ),
        "semantic_entailment_status": semantic_status,
        "semantic_entailment_error": semantic_error,
        "details": details,
    }


def prune_unsupported_claims(text: str, audit: dict) -> tuple[str, list[str]]:
    """Fail closed while preserving supported sentences on a mixed line."""
    invalid_claims = [
        re.sub(_WEB_CITATION_GROUP, "", str(item.get("sentence") or "")).strip(" 。！？.!?")
        for item in audit.get("details", [])
        if item.get("status") != "ok"
    ]
    if not invalid_claims:
        return text, []
    kept = []
    removed = []
    for line in str(text).splitlines():
        if (
            not line.strip()
            or re.match(r"^\s*#{1,6}\s+", line)
            or re.fullmatch(
                r"\s*(?:(?:\d+[.)、]\s*)?\*{1,2}[^\u3002！？!?]{2,100}[:：]\*{1,2}|"
                r"\d+[.)、]\s*[^\u3002！？!?]{2,100}[:：])\s*",
                line,
            )
        ):
            kept.append(line)
            continue
        # Attach a trailing citation to the sentence it supports before
        # splitting.  This mirrors _sentences and prevents a citation-only
        # fragment from surviving after its unsupported claim was removed.
        group_pattern = r"\[(?=[^\]]*\bS\d+\b)[^\]]+\]"
        prepared = re.sub(
            rf"([。！？!?])\s*((?:{group_pattern})+)",
            r"\2\1",
            line,
            flags=re.IGNORECASE,
        )
        fragments = [
            match.group(0) for match in re.finditer(r".+?(?:[。！？!?]|$)", prepared)
            if match.group(0)
        ] or [prepared]
        kept_fragments = []
        for fragment in fragments:
            normalized = re.sub(_WEB_CITATION_GROUP, "", fragment).strip(" \t-*#。！？.!?")
            matched = next(
                (
                    claim for claim in invalid_claims
                    if claim and normalized and (claim in normalized or normalized in claim)
                ),
                "",
            )
            if matched:
                removed.append(matched)
            else:
                kept_fragments.append(fragment)
        if kept_fragments:
            kept.append("".join(kept_fragments).rstrip())
    result = remove_orphan_markdown("\n".join(kept).strip())
    if removed and not result:
        result = "現有公開來源不足以支持可驗證結論，已移除未通過引用驗證的內容。"
    return result, removed


def answer_has_substantive_web_content(text: str) -> bool:
    """Return false for empty outlines, generic caveats and source headings."""
    claims = _sentences(text)
    substantive = [
        item for item in claims
        if not re.search(
            r"^(?:注意事項|免責聲明|資料來源|參考來源|"
            r"現有公開來源不足以支持|目前取得的公開資料不足)|"
            r"(?:投資前|僅供參考|無法保證|請以官方).{0,30}(?:為準|資訊)",
            item,
            re.IGNORECASE,
        )
    ]
    return len(substantive) >= 1 and sum(len(item) for item in substantive) >= 16


def insufficient_evidence_answer(prompt: str, sources: list[dict]) -> str:
    """Produce an honest, useful terminal answer instead of an empty outline."""
    relative = bool(re.search(r"今天|今日|現在|目前|即時|本日|today|current", prompt, re.IGNORECASE))
    finance = bool(re.search(r"股市|股價|大盤|指數|台股|美股|日股|港股|market|stock", prompt, re.IGNORECASE))
    scope_hint = (
        "請指定要查詢的市場（例如台股、美股、日股或全球市場）後重新送出。"
        if finance and not re.search(r"台股|美股|日股|港股|陸股|歐股|全球", prompt, re.IGNORECASE)
        else "請補充更精確的市場、日期或主題後重新查詢。"
    )
    date_text = datetime.now().astimezone().date().isoformat() if relative else "本次查詢"
    lines = [
        f"目前取得的公開資料不足以對「{prompt.strip()}」做出可逐句驗證的可靠摘要。",
        (
            f"為避免把不同日期或市場的數字混在一起，本次沒有推測漲跌幅；查詢基準日期為 {date_text}。"
            if finance else "為避免加入未經來源支持的內容，本次沒有推測缺漏資訊。"
        ),
        scope_hint,
    ]
    return "\n\n".join(lines[:3])


def detect_source_conflicts(sources: list[dict]) -> list[dict]:
    """Find high-overlap evidence passages that disagree on facts or negation."""
    def fact_groups(values: set[str]) -> dict[str, set[str]]:
        groups: dict[str, set[str]] = {}
        for value in values:
            match = re.search(
                r"(%|％|tb/s|gb/s|mb/s|tb|gb|mb|kb|ghz|mhz|kw|w|v|a|"
                r"毫秒|秒|分鐘|小時|天|筆|個|次|年|月|日)$",
                value,
                re.IGNORECASE,
            )
            if match:
                groups.setdefault(match.group(1).casefold(), set()).add(value)
        return groups

    evidence = []
    for source in sources:
        if source.get("adoption_status") != "adopted":
            continue
        for chunk in source.get("evidence_chunks") or []:
            text = str(chunk.get("text") or "")
            evidence.append({
                "citation_id": source.get("citation_id"),
                "chunk_id": chunk.get("chunk_id"),
                "text": text,
                "tokens": _evidence_tokens(text),
                "facts": extract_facts(text),
                "fact_groups": fact_groups(extract_facts(text)),
                "negative": bool(_NEGATION_RE.search(text)),
            })
    conflicts = []
    for left_index, left in enumerate(evidence):
        for right in evidence[left_index + 1:]:
            if left["citation_id"] == right["citation_id"]:
                continue
            overlap = len(left["tokens"] & right["tokens"]) / max(1, min(len(left["tokens"]), len(right["tokens"])))
            if overlap < 0.30:
                continue
            common_groups = set(left["fact_groups"]) & set(right["fact_groups"])
            different_facts = any(
                left["fact_groups"][group].isdisjoint(right["fact_groups"][group])
                for group in common_groups
            )
            negation_conflict = left["negative"] != right["negative"]
            if different_facts or negation_conflict:
                conflicts.append({
                    "left": left["chunk_id"], "right": right["chunk_id"],
                    "left_source": left["citation_id"], "right_source": right["citation_id"],
                    "overlap": round(overlap, 3),
                    "reason": "fact_mismatch" if different_facts else "negation_mismatch",
                })
    return conflicts[:100]
