"""Section-aware lexical retrieval plans for knowledge document production.

The module deliberately works without an embedding endpoint.  FTS5 remains the
candidate generator while document structure, exact terminology and source
diversity provide deterministic ranking and coverage signals.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable, Iterable


SearchMany = Callable[..., list[dict]]
SearchManyBatch = Callable[..., list[list[dict]]]
Reranker = Callable[[str, list[dict], int], list[dict]]


_SYNONYMS = {
    "介接": ("整合", "接口", "API", "交換", "串接"),
    "整合": ("介接", "ETL", "資料交換", "串接"),
    "安全": ("資安", "權限", "授權", "驗證", "加密", "稽核"),
    "資料庫": ("資料表", "欄位", "SQL", "schema", "資料模型"),
    "功能": ("需求", "規格", "流程", "使用案例", "驗收"),
    "架構": ("元件", "模組", "部署", "層級", "拓樸"),
    "監測": ("監控", "預警", "告警", "指標", "儀表板"),
    "風險": ("預警", "異常", "告警", "評分", "預測"),
    "效能": ("性能", "容量", "回應時間", "吞吐量", "可用性"),
    "維運": ("監控", "日誌", "備份", "復原", "告警"),
}


def _terms(value: str) -> set[str]:
    text = str(value).casefold()
    latin = set(re.findall(r"[a-z0-9_.+/-]{2,}", text))
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", text)
    chinese = {
        run[index:index + 2]
        for run in chinese_runs
        for index in range(max(0, len(run) - 1))
    }
    return latin | chinese


def _clean(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _section_values(section: dict) -> list[str]:
    values = [_clean(section.get("title")), _clean(section.get("section_id"))]
    for table in section.get("tables", []) or []:
        values.extend((_clean(table.get("title")), _clean(table.get("table_id"))))
        for field in table.get("fields", []) or []:
            values.extend((_clean(field.get("title")), _clean(field.get("field_id"))))
    return [value for value in values if value]


def build_task_queries(prompt: str, *, max_queries: int = 10) -> list[str]:
    """Expand a non-template knowledge request into bounded lexical subqueries."""
    original = _clean(prompt)
    queries = [original]
    segments = [
        _clean(item)
        for item in re.split(r"[\n。！？!?；;]+", original)
        if 2 <= len(_clean(item)) <= 180
    ]
    queries.extend(segments[:6])
    for keyword, synonyms in _SYNONYMS.items():
        if keyword in original:
            queries.append(f"{keyword} {' '.join(synonyms)}")
    return list(dict.fromkeys(query for query in queries if query))[:max_queries]


def build_chapter_queries(prompt: str, section: dict, *, max_queries: int = 10) -> list[str]:
    """Create several bounded FTS queries from one template section contract."""
    title = _clean(section.get("title")) or _clean(section.get("section_id"))
    values = _section_values(section)
    field_values = values[2:]
    queries = [title]
    if title and prompt:
        queries.append(f"{title} {_clean(prompt)[:500]}")
    queries.extend(f"{title} {value}" for value in field_values[:5] if value != title)

    expanded: list[str] = []
    for keyword, synonyms in _SYNONYMS.items():
        if keyword in title:
            expanded.append(f"{title} {' '.join(synonyms)}")
    queries.extend(expanded)

    # Keep one compact, high-signal query made from all authored template terms.
    authored = list(dict.fromkeys(value for value in values if len(value) <= 80))
    if len(authored) > 1:
        queries.append(" ".join(authored[:8]))
    return list(dict.fromkeys(query for query in queries if query))[:max_queries]


def fallback_chapter_queries(prompt: str, section: dict) -> list[str]:
    """Broaden a low-confidence search without silently inventing evidence."""
    title = _clean(section.get("title")) or _clean(section.get("section_id"))
    title_terms = sorted(_terms(title), key=lambda value: (-len(value), value))
    queries = [*title_terms[:8]]
    for keyword, synonyms in _SYNONYMS.items():
        if keyword in title:
            queries.extend(synonyms)
    prompt_terms = sorted(_terms(prompt), key=lambda value: (-len(value), value))
    if title_terms and prompt_terms:
        queries.append(" ".join([*title_terms[:4], *prompt_terms[:6]]))
    return list(dict.fromkeys(_clean(query) for query in queries if _clean(query)))[:12]


def chapter_top_k(base_top_k: int, section: dict) -> int:
    """Allocate evidence by section complexity instead of one document-wide cap."""
    tables = section.get("tables", []) or []
    fields = sum(len(table.get("fields", []) or []) for table in tables)
    complexity_bonus = min(10, len(tables) * 2 + fields // 3)
    return max(6, min(24, int(base_top_k) + complexity_bonus))


def _deduplicate(chunks: Iterable[dict]) -> list[dict]:
    by_id: dict[str, dict] = {}
    seen_text: set[str] = set()
    for chunk in chunks:
        knowledge_id = str(chunk.get("knowledge_id", ""))
        text_key = re.sub(r"\s+", "", str(chunk.get("text", ""))).casefold()[:1200]
        if text_key and text_key in seen_text and knowledge_id not in by_id:
            continue
        previous = by_id.get(knowledge_id)
        if previous is None or float(chunk.get("score") or 0) > float(previous.get("score") or 0):
            by_id[knowledge_id] = dict(chunk)
        if text_key:
            seen_text.add(text_key)
    return sorted(
        by_id.values(),
        key=lambda item: (-float(item.get("score") or 0), str(item.get("source", "")), int(item.get("chunk_no") or 0)),
    )


def retrieval_audit(section: dict, queries: list[str], chunks: list[dict], *, fallback_used: bool) -> dict:
    section_terms = _terms(" ".join(_section_values(section)))
    retrieved_terms = _terms(" ".join(str(item.get("text", "")) for item in chunks))
    term_coverage = len(section_terms & retrieved_terms) / max(1, len(section_terms))
    best_score = max((float(item.get("score") or 0) for item in chunks), default=0.0)
    low_confidence = not chunks or (len(chunks) < 2 and best_score < 0.12) or (
        best_score < 0.055 and term_coverage < 0.2
    )
    reasons = []
    if not chunks:
        reasons.append("沒有找到符合門檻的知識片段")
    if chunks and best_score < 0.055:
        reasons.append("最高檢索分數偏低")
    if section_terms and term_coverage < 0.2:
        reasons.append("範本章節詞彙覆蓋不足")
    source_counts = Counter(str(item.get("source", "")) for item in chunks)
    return {
        "status": "insufficient" if low_confidence else "ready",
        "section_id": str(section.get("section_id", "")),
        "title": str(section.get("title", "")),
        "queries": queries,
        "fallback_used": fallback_used,
        "selected_chunks": len(chunks),
        "sources": sorted(source for source in source_counts if source),
        "source_counts": dict(source_counts),
        "best_score": round(best_score, 4),
        "term_coverage": round(term_coverage, 4),
        "low_confidence": low_confidence,
        "reasons": reasons,
        "knowledge_ids": [str(item.get("knowledge_id", "")) for item in chunks],
    }


def retrieve_chapter_knowledge(
    search_many: SearchMany,
    prompt: str,
    section: dict,
    *,
    base_top_k: int = 12,
    reranker: Reranker | None = None,
) -> dict:
    """Retrieve, broaden if needed, optionally rerank, and return an auditable pack."""
    limit = chapter_top_k(base_top_k, section)
    tables = section.get("tables", []) or []
    field_count = sum(len(table.get("fields", []) or []) for table in tables)
    # A table-heavy chapter may legitimately draw most evidence from one
    # authoritative specification. Do not discard later rows merely to force
    # artificial source diversity.
    source_limit = max(4, min(limit, 8 + field_count // 2))
    queries = build_chapter_queries(prompt, section)
    chunks = search_many(
        queries,
        top_k=limit,
        max_chars=max(18_000, min(70_000, limit * 2600)),
        min_score=0.035,
        per_source_limit=source_limit,
    )
    first_audit = retrieval_audit(section, queries, chunks, fallback_used=False)
    fallback_used = first_audit["low_confidence"]
    if fallback_used:
        fallback_queries = fallback_chapter_queries(prompt, section)
        broadened = search_many(
            fallback_queries,
            top_k=limit,
            max_chars=max(18_000, min(70_000, limit * 2600)),
            min_score=0.012,
            per_source_limit=source_limit,
        )
        chunks = _deduplicate([*chunks, *broadened])[:limit]
        queries = list(dict.fromkeys([*queries, *fallback_queries]))
    if reranker and len(chunks) > 4:
        chunks = reranker(str(section.get("title") or section.get("section_id") or prompt), chunks, limit)
    return {
        "section_id": str(section.get("section_id", "")),
        "title": str(section.get("title", "")),
        "queries": queries,
        "chunks": chunks,
        "audit": retrieval_audit(section, queries, chunks, fallback_used=fallback_used),
    }


def retrieve_chapters_knowledge_batch(
    search_many_batch: SearchManyBatch,
    prompt: str,
    sections: list[dict],
    *,
    base_top_k: int = 12,
    reranker: Reranker | None = None,
) -> list[dict]:
    """Retrieve all chapter packs with at most two batched embedding phases.

    Initial canonical queries for every chapter are embedded together. Only
    chapters whose first-pass evidence is low-confidence enter one additional
    batched fallback phase. Per-chapter limits, deduplication, reranking and
    audit semantics remain identical to ``retrieve_chapter_knowledge``.
    """
    section_list = [dict(section) for section in sections]
    if not section_list:
        return []
    plans: list[dict] = []
    initial_requests: list[dict] = []
    for section in section_list:
        limit = chapter_top_k(base_top_k, section)
        tables = section.get("tables", []) or []
        field_count = sum(len(table.get("fields", []) or []) for table in tables)
        source_limit = max(4, min(limit, 8 + field_count // 2))
        queries = build_chapter_queries(prompt, section)
        max_chars = max(18_000, min(70_000, limit * 2600))
        plans.append({
            "section": section,
            "limit": limit,
            "source_limit": source_limit,
            "max_chars": max_chars,
            "queries": queries,
        })
        initial_requests.append({
            "queries": queries,
            "top_k": limit,
            "max_chars": max_chars,
            "min_score": 0.035,
            "per_source_limit": source_limit,
        })
    initial_results = search_many_batch(initial_requests)
    if len(initial_results) != len(plans):
        raise ValueError("批次逐章檢索結果數量與章節規劃不一致")

    low_confidence_indexes: list[int] = []
    for index, (plan, chunks) in enumerate(zip(plans, initial_results)):
        plan["chunks"] = list(chunks)
        audit = retrieval_audit(
            plan["section"], plan["queries"], plan["chunks"], fallback_used=False
        )
        if audit["low_confidence"]:
            plan["fallback_queries"] = fallback_chapter_queries(prompt, plan["section"])
            low_confidence_indexes.append(index)

    if low_confidence_indexes:
        fallback_requests = [
            {
                "queries": plans[index]["fallback_queries"],
                "top_k": plans[index]["limit"],
                "max_chars": plans[index]["max_chars"],
                "min_score": 0.012,
                "per_source_limit": plans[index]["source_limit"],
            }
            for index in low_confidence_indexes
        ]
        fallback_results = search_many_batch(fallback_requests)
        if len(fallback_results) != len(low_confidence_indexes):
            raise ValueError("批次低信心補查結果數量與章節規劃不一致")
        for index, broadened in zip(low_confidence_indexes, fallback_results):
            plan = plans[index]
            plan["chunks"] = _deduplicate([
                *plan["chunks"], *list(broadened),
            ])[:plan["limit"]]
            plan["queries"] = list(dict.fromkeys([
                *plan["queries"], *plan["fallback_queries"],
            ]))

    packs: list[dict] = []
    low_confidence_set = set(low_confidence_indexes)
    for index, plan in enumerate(plans):
        section = plan["section"]
        chunks = list(plan["chunks"])
        if reranker and len(chunks) > 4:
            chunks = reranker(
                str(section.get("title") or section.get("section_id") or prompt),
                chunks,
                plan["limit"],
            )
        fallback_used = index in low_confidence_set
        packs.append({
            "section_id": str(section.get("section_id", "")),
            "title": str(section.get("title", "")),
            "queries": list(plan["queries"]),
            "chunks": chunks,
            "audit": retrieval_audit(
                section, plan["queries"], chunks, fallback_used=fallback_used
            ),
        })
    return packs


def public_knowledge_map(packs: Iterable[dict]) -> list[dict]:
    """Strip evidence bodies while retaining a user-reviewable source manifest."""
    return [
        {
            "section_id": pack.get("section_id", ""),
            "title": pack.get("title", ""),
            "status": pack.get("audit", {}).get("status", "insufficient"),
            "queries": list(pack.get("queries", [])),
            "sources": list(pack.get("audit", {}).get("sources", [])),
            "knowledge_ids": list(pack.get("audit", {}).get("knowledge_ids", [])),
            "selected_chunks": pack.get("audit", {}).get("selected_chunks", 0),
            "best_score": pack.get("audit", {}).get("best_score", 0.0),
            "term_coverage": pack.get("audit", {}).get("term_coverage", 0.0),
            "fallback_used": bool(pack.get("audit", {}).get("fallback_used")),
            "reasons": list(pack.get("audit", {}).get("reasons", [])),
        }
        for pack in packs
    ]
