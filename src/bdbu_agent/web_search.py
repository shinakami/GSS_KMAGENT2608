"""Auditable web research: full text, stable citations, quality scoring and claim checks."""

from __future__ import annotations

import ipaddress
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from pypdf import PdfReader

from .chat_jobs import ChatJobCancelled, emit_progress
from .knowledge_grounding import extract_facts
from .web_retrieval import rank_web_evidence


USER_AGENT = "BDBU-Agent/1.0 (+web research; user-initiated)"
TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid"}
_CACHE_LOCK = threading.RLock()
_SEARCH_CACHE: dict[str, tuple[float, list[dict]]] = {}
_FETCH_CACHE: dict[str, tuple[float, dict]] = {}
_WEB_CITATION_GROUP = re.compile(r"\[(?=[^\]]*\bS\d+\b)[^\]]+\]", re.IGNORECASE)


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


def _extract_html(data: bytes, encoding: str | None) -> tuple[str, str]:
    soup = BeautifulSoup(data, "html.parser", from_encoding=encoding)
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "form"]):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines = [re.sub(r"\s+", " ", value).strip() for value in root.stripped_strings]
    text = "\n".join(value for value in lines if value)
    return title, text


def _extract_pdf(data: bytes) -> str:
    reader = PdfReader(BytesIO(data))
    return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages if page.extract_text())


def fetch_source(source: dict, timeout: float = 8, max_chars: int = 16000) -> dict:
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
                headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/pdf,text/plain;q=0.9,*/*;q=0.2"},
                allow_redirects=False,
            )
            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("location")
                if not location:
                    raise ValueError("重新導向沒有目標網址")
                url = urljoin(url, location)
                continue
            response.raise_for_status()
            if len(response.content) > 12 * 1024 * 1024:
                raise ValueError("網頁內容超過 12 MB")
            content_type = response.headers.get("content-type", "").lower()
            if "pdf" in content_type or urlsplit(url).path.lower().endswith(".pdf"):
                title, text = enriched.get("title", ""), _extract_pdf(response.content)
                kind = "pdf"
            elif "html" in content_type or not content_type or "text/" in content_type:
                title, text = _extract_html(response.content, response.encoding)
                kind = "html"
            else:
                raise ValueError(f"不支援的網頁內容類型：{content_type or 'unknown'}")
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if len(text) < 80:
                raise ValueError("網頁沒有足夠的可讀文字")
            enriched.update({
                "url": canonical_url(url),
                "title": title or enriched.get("title") or url,
                "full_text": text[:max_chars],
                "content_chars": len(text),
                "fetch_status": "ok",
                "content_type": kind,
            })
            with _CACHE_LOCK:
                _FETCH_CACHE[cache_key] = (time.monotonic() + 900, {
                    key: enriched[key] for key in (
                        "url", "title", "full_text", "content_chars", "fetch_status", "content_type"
                    )
                })
            break
        else:
            raise ValueError("重新導向次數過多")
    except Exception as exc:
        enriched.update({"full_text": "", "content_chars": 0, "fetch_status": "failed", "fetch_error": str(exc)[:300]})
    return score_source_quality(enriched)


def score_source_quality(source: dict) -> dict:
    """Return a transparent heuristic quality score, not a truth guarantee."""
    scored = dict(source)
    parts = urlsplit(scored.get("url", ""))
    host = (parts.hostname or "").lower()
    path = parts.path.lower()
    score = 30
    reasons = []
    if parts.scheme == "https":
        score += 8
        reasons.append("HTTPS")
    if host.endswith((".gov", ".gov.tw", ".edu", ".edu.tw")):
        score += 24
        reasons.append("政府／教育機構網域")
    elif host.endswith(".org"):
        score += 8
        reasons.append("非營利組織網域")
    if any(token in path for token in ("report", "research", "publication", "docs", "press", ".pdf")):
        score += 8
        reasons.append("疑似原始文件或正式發布頁")
    if scored.get("fetch_status") == "ok":
        score += 15
        reasons.append("已成功讀取全文")
    else:
        score -= 12
        reasons.append("只能使用搜尋摘要")
    content_chars = int(scored.get("content_chars") or 0)
    if content_chars >= 2000:
        score += 10
        reasons.append("內容資訊量充足")
    if not scored.get("title") or not scored.get("snippet"):
        score -= 5
    score = max(0, min(100, score))
    label = "高" if score >= 75 else "中" if score >= 50 else "低"
    scored.update({"quality_score": score, "quality_label": label, "quality_reasons": reasons})
    return scored


def search_web(query: str, max_results: int | None = None) -> list[dict]:
    cache_key = f"{query.strip().lower()}|{max_results}"
    with _CACHE_LOCK:
        cached = _SEARCH_CACHE.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return [dict(item) for item in cached[1]]
    results = DDGS(timeout=15).text(query, region="tw-tzh", safesearch="moderate", max_results=max_results)
    sources = []
    for item in results or []:
        url = item.get("href") or item.get("url")
        if not url:
            continue
        sources.append({
            "title": item.get("title") or url,
            "url": canonical_url(url),
            "snippet": item.get("body") or item.get("snippet") or "",
            "queries": [query],
        })
    with _CACHE_LOCK:
        _SEARCH_CACHE[cache_key] = (time.monotonic() + 300, [dict(item) for item in sources])
    return sources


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
            for field in (
                "title", "snippet", "full_text", "content_chars", "fetch_status", "fetch_error",
                "content_type", "quality_score", "quality_label", "quality_reasons", "search_rank",
                "relevance_score", "evidence_chunks", "evidence_score", "adoption_status",
                "adoption_reasons",
            ):
                if item.get(field) not in (None, "", []):
                    current[field] = item[field]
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
        key=lambda item: (item.get("relevance_score", 0), item.get("quality_score", 0)),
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
    discovered = []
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
    selected = ranked[:fetch_limit]
    emit_progress(
        report,
        "篩選網路來源",
        15,
        f"找到 {len(before_fetch)} 個不重複來源，優先讀取 {len(selected)} 個全文",
    )
    enriched = enrich_sources(selected, cancelled=cancelled, report=report)
    emit_progress(report, "排序網頁證據", 31, "全文分段、BM25 排序及語意 RRF 融合")
    ranked_evidence, evidence_audit = rank_web_evidence(
        enriched,
        clean_queries,
        mode=mode,
        cancelled=cancelled,
    )
    merged = merge_sources(ranked, ranked_evidence)
    for item in merged:
        if not item.get("adoption_status"):
            item["adoption_status"] = "catalog_only"
            item["adoption_reasons"] = ["本輪未讀取全文，僅保留於來源目錄"]
    merged.sort(key=lambda item: int(item.get("citation_id") or 10**9))
    plan = {
        "mode": mode,
        "queries": clean_queries,
        "discovered": len(discovered),
        "unique_sources": max(0, len(merged) - len(existing or [])),
        "full_text_ok": sum(1 for item in enriched if item.get("fetch_status") == "ok"),
        "full_text_attempted": len(selected),
        "metadata_only": max(0, len(before_fetch) - len(selected)),
        "source_catalog_unbounded": True,
        "evidence_full_text_batch": fetch_limit,
        "web_evidence": evidence_audit,
        "note": "來源目錄保留所有搜尋結果；僅將通過全文分段、BM25＋Embedding RRF 排序與品質門檉的證據送入模型。",
        "errors": errors,
    }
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


def _sentences(text: str) -> list[str]:
    group_pattern = r"\[(?=[^\]]*\bS\d+\b)[^\]]+\]"
    text = re.sub(rf"([。！？!?])\s*((?:{group_pattern})+)", r"\2\1", text, flags=re.IGNORECASE)
    parts = re.split(r"(?<=[。！？!?])|(?<=\.)\s+|\n+", text)
    return [part.strip(" \t-*#") for part in parts if len(part.strip(" \t-*#")) >= 8]


def validate_citations(text: str, sources: list[dict]) -> dict:
    """Audit every meaningful sentence for citation presence and lexical evidence support."""
    source_map = {
        citation_id: item
        for index, item in enumerate(sources, 1)
        for citation_id in [item.get("citation_id", index)]
        if isinstance(citation_id, int) and not isinstance(citation_id, bool) and citation_id > 0
    }
    details = []
    for sentence in _sentences(text):
        ids = list(dict.fromkeys(
            int(value)
            for group in _WEB_CITATION_GROUP.findall(sentence)
            for value in re.findall(r"\bS(\d+)\b", group, re.IGNORECASE)
        ))
        invalid = [value for value in ids if value not in source_map]
        claim_tokens = _evidence_tokens(sentence)
        claim_facts = extract_facts(sentence)
        support = []
        for citation_id in ids:
            source = source_map.get(citation_id)
            if not source:
                continue
            quality_accepted = source.get("adoption_status") in (None, "", "adopted")
            selected_chunks = source.get("evidence_chunks") or []
            selected_text = " ".join(str(item.get("text", "")) for item in selected_chunks)
            evidence = " ".join((
                source.get("title", ""),
                source.get("snippet", ""),
                selected_text or source.get("full_text", ""),
            ))
            evidence_tokens = _evidence_tokens(evidence)
            overlap = len(claim_tokens & evidence_tokens) / max(1, len(claim_tokens))
            evidence_facts = extract_facts(evidence)
            fact_mismatches = sorted(claim_facts - evidence_facts)
            support.append({
                "citation_id": citation_id,
                "overlap": round(overlap, 3),
                "fact_mismatches": fact_mismatches,
                "quality_accepted": quality_accepted,
                "adoption_status": source.get("adoption_status") or "legacy",
                "supported": quality_accepted and overlap >= 0.20 and not fact_mismatches,
            })
        status = "ok" if ids and not invalid and any(item["supported"] for item in support) else "invalid"
        if not ids:
            status = "uncited"
        details.append({"sentence": sentence, "citations": ids, "invalid_ids": invalid, "support": support, "status": status})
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
        "details": details,
    }
