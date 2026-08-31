"""Chunk-level BM25/embedding fusion for fetched public web evidence."""

from __future__ import annotations

import math
import os
import re
import time
from pathlib import Path

from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from .embedding_service import shared_embedding_service
from .web_evidence_index import WebEvidenceIndex


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _tokens(text: str) -> list[str]:
    cleaned = str(text).casefold()
    latin = re.findall(r"[a-z0-9][a-z0-9_.%/+-]{1,}", cleaned)
    chinese_runs = re.findall(r"[\u3400-\u9fff]+", cleaned)
    chinese = [
        run[index:index + 2]
        for run in chinese_runs
        for index in range(max(0, len(run) - 1))
    ]
    return [*latin, *chinese]


def _text_units(text: str, maximum: int) -> list[str]:
    units: list[str] = []
    for paragraph in re.split(r"\n+", str(text)):
        paragraph = re.sub(r"\s+", " ", paragraph).strip()
        if not paragraph:
            continue
        if len(paragraph) <= maximum:
            units.append(paragraph)
            continue
        sentences = [
            item.strip()
            for item in re.split(r"(?<=[。！？!?])|(?<=\.)\s+", paragraph)
            if item.strip()
        ]
        if len(sentences) <= 1:
            units.extend(paragraph[start:start + maximum] for start in range(0, len(paragraph), maximum))
            continue
        current = ""
        for sentence in sentences:
            if current and len(current) + 1 + len(sentence) > maximum:
                units.append(current)
                current = ""
            if len(sentence) > maximum:
                if current:
                    units.append(current)
                    current = ""
                units.extend(sentence[start:start + maximum] for start in range(0, len(sentence), maximum))
            else:
                current = f"{current} {sentence}".strip()
        if current:
            units.append(current)
    return units


def segment_web_source(
    source: dict,
    *,
    target_chars: int = 1200,
    maximum_chars: int = 1600,
    overlap_chars: int = 160,
) -> list[dict]:
    """Split one fetched page into deterministic, citation-owned evidence units."""
    text = str(source.get("full_text") or "").strip()
    if not text:
        return []
    target_chars = max(300, int(target_chars))
    maximum_chars = max(target_chars, int(maximum_chars))
    overlap_chars = max(0, min(int(overlap_chars), target_chars // 3))
    units = _text_units(text, maximum_chars)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if current and len(candidate) > target_chars:
            chunks.append(current)
            overlap = current[-overlap_chars:].lstrip() if overlap_chars else ""
            current = f"{overlap}\n{unit}".strip()
            if len(current) > maximum_chars:
                chunks.append(current[:maximum_chars])
                current = current[maximum_chars - overlap_chars:].strip()
        else:
            current = candidate
    if current:
        chunks.append(current[:maximum_chars])

    citation_id = source.get("citation_id")
    source_key = f"S{citation_id}" if isinstance(citation_id, int) else "WEB"
    return [
        {
            "chunk_id": f"{source_key}-C{index}",
            "citation_id": citation_id,
            "url": source.get("url", ""),
            "title": source.get("title", ""),
            "source_rank": int(source.get("search_rank") or 0),
            "chunk_no": index,
            "text": value,
        }
        for index, value in enumerate(chunks, 1)
        if value.strip()
    ]


def _bm25_rank(chunks: list[dict], queries: list[str], candidate_count: int) -> list[dict]:
    nodes = [
        TextNode(id_=item["chunk_id"], text=" ".join(_tokens(
            f"{item.get('title', '')} {item.get('text', '')}"
        )) or "__empty__")
        for item in chunks
    ]
    if not nodes:
        return []
    retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=min(max(1, candidate_count), len(nodes)),
        skip_stemming=True,
    )
    by_id = {item["chunk_id"]: dict(item) for item in chunks}
    hits: dict[str, dict] = {}
    for query in queries:
        tokenized = " ".join(_tokens(query))
        if not tokenized:
            continue
        for rank, result in enumerate(retriever.retrieve(tokenized), 1):
            score = float(result.score or 0.0)
            if score <= 0:
                continue
            chunk_id = str(result.node.node_id)
            item = hits.setdefault(chunk_id, {**by_id[chunk_id], "bm25_score": score, "query_ranks": []})
            item["bm25_score"] = max(float(item["bm25_score"]), score)
            item["query_ranks"].append(rank)
    ranked = sorted(
        hits.values(),
        key=lambda item: (
            min(item["query_ranks"]), -float(item["bm25_score"]), item["chunk_id"]
        ),
    )
    for rank, item in enumerate(ranked, 1):
        item["bm25_rank"] = rank
    return ranked[:candidate_count]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    denominator = math.sqrt(sum(value * value for value in left)) * math.sqrt(
        sum(value * value for value in right)
    )
    return sum(a * b for a, b in zip(left, right)) / denominator if denominator else 0.0


def _configured_embedding_service():
    model = os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
    if not model:
        return None
    base_url = (
        os.getenv("LOCAL_EMBEDDING_BASE_URL")
        or os.getenv("LOCAL_LLM_BASE_URL", "")
    ).strip()
    api_key = os.getenv("LOCAL_EMBEDDING_API_KEY") or os.getenv("LOCAL_LLM_API_KEY", "")
    batch_size = _bounded_int("LOCAL_EMBEDDING_BATCH_SIZE", 8, 1, 64)
    return shared_embedding_service(
        model=model,
        base_url=base_url,
        api_key=api_key,
        cache_database=Path(".bdbu_data/embedding_cache.sqlite3"),
        batch_size=batch_size,
    )


def _adoption(source: dict) -> tuple[str, list[str]]:
    threshold = _bounded_int("BDBU_WEB_MIN_QUALITY_SCORE", 60, 0, 100)
    reasons: list[str] = []
    if source.get("eligibility_rejection"):
        return "rejected", [str(source["eligibility_rejection"])]
    if source.get("fetch_status") != "ok":
        return "catalog_only", ["未取得可驗證全文"]
    if not source.get("evidence_chunks"):
        return "rejected", ["全文沒有與查詢相關的可採用片段"]
    quality = int(source.get("quality_score") or 0)
    if quality < threshold:
        return "review_only", [f"來源品質 {quality} 低於採用門檻 {threshold}"]
    reasons.extend(["已讀取全文", "通過來源品質門檻", "具有BM25或語意相關片段"])
    return "adopted", reasons


def rank_web_evidence(
    sources: list[dict],
    queries: list[str],
    *,
    mode: str = "deep",
    embedding_service=None,
    evidence_index: WebEvidenceIndex | None = None,
    cancelled=lambda: False,
) -> tuple[list[dict], dict]:
    """Rank fetched page chunks with BM25 + embedding RRF and gate adoption."""
    started = time.perf_counter()
    index = evidence_index or WebEvidenceIndex()
    chunks: list[dict] = []
    index_status = "ready"
    index_error = ""
    for source in sources:
        try:
            chunks.extend(index.load_or_index(
                source, lambda source=source: segment_web_source(source), _tokens
            ))
        except Exception as exc:
            index_status = "fallback_memory"
            index_error = str(exc)[:300]
            chunks.extend(segment_web_source(source))
    segmentation_ms = (time.perf_counter() - started) * 1000
    candidate_count = min(len(chunks), 32 if mode == "quick" else 64)
    bm25_started = time.perf_counter()
    try:
        bm25 = index.bm25_search(chunks, queries, _tokens, candidate_count) if chunks else []
    except Exception as exc:
        index_status = "fallback_memory"
        index_error = str(exc)[:300]
        bm25 = _bm25_rank(chunks, queries, candidate_count) if chunks else []
    query_token_sets = [set(_tokens(query)) for query in queries if _tokens(query)]
    # Chinese bigram queries become long after date anchoring and query
    # expansion. 0.12 rejected first-party index APIs that shared several exact
    # market terms; 0.08 remains an absolute non-zero gate without that failure.
    minimum_lexical = _bounded_float("BDBU_WEB_MIN_LEXICAL_SCORE", 0.08, 0.0, 1.0)
    for item in bm25:
        chunk_tokens = set(_tokens(f"{item.get('title', '')} {item.get('text', '')}"))
        item["lexical_score"] = round(max(
            (len(chunk_tokens & query_tokens) / max(1, len(query_tokens)) for query_tokens in query_token_sets),
            default=0.0,
        ), 6)
    bm25 = [item for item in bm25 if float(item["lexical_score"]) >= minimum_lexical]
    for rank, item in enumerate(bm25, 1):
        item["bm25_rank"] = rank
    bm25_ms = (time.perf_counter() - bm25_started) * 1000

    embedding_status = "disabled"
    embedding_error = ""
    embedding_audit: dict = {}
    semantic_ranked: list[dict] = []
    service = None if embedding_service is False else (
        embedding_service if embedding_service is not None else _configured_embedding_service()
    )
    semantic_limit = _bounded_int("BDBU_WEB_EMBEDDING_CANDIDATES", 128, 8, 512)
    # Semantic retrieval must not be restricted to BM25 hits; otherwise RRF is
    # only a lexical re-ranker and cannot rescue synonym/paraphrase matches.
    bm25_ids = {item["chunk_id"] for item in bm25}
    semantic_pool = [*bm25]
    semantic_pool.extend(item for item in chunks if item["chunk_id"] not in bm25_ids)
    semantic_pool = semantic_pool[:semantic_limit]
    if service is not None and semantic_pool:
        if cancelled():
            raise InterruptedError("web evidence ranking cancelled")
        try:
            query_vectors, query_audit = service.embed_many(
                [str(query)[:2000] for query in queries], input_kind="query", cancelled=cancelled
            )
            chunk_vectors, chunk_audit = service.embed_many(
                [item["text"] for item in semantic_pool], input_kind="text", cancelled=cancelled
            )
            semantic_ranked = [
                {
                    **item,
                    "semantic_query_scores": [
                        round(max(0.0, _cosine(query_vector, vector)), 6)
                        for query_vector in query_vectors
                    ],
                    "semantic_score": max(
                        (max(0.0, _cosine(query_vector, vector)) for query_vector in query_vectors),
                        default=0.0,
                    ),
                }
                for item, vector in zip(semantic_pool, chunk_vectors)
            ]
            minimum_semantic = _bounded_float("BDBU_WEB_MIN_SEMANTIC_SCORE", 0.45, 0.0, 1.0)
            semantic_ranked = [
                item for item in semantic_ranked
                if float(item["semantic_score"]) >= minimum_semantic
            ]
            semantic_ranked.sort(
                key=lambda item: (-float(item["semantic_score"]), item["chunk_id"])
            )
            for rank, item in enumerate(semantic_ranked, 1):
                item["semantic_rank"] = rank
            embedding_status = "ready"
            embedding_audit = {"query": query_audit, "chunks": chunk_audit}
        except Exception as exc:
            if cancelled():
                raise InterruptedError("web evidence ranking cancelled") from exc
            embedding_status = "fallback_bm25"
            embedding_error = str(exc)[:300]

    bm25_by_id = {item["chunk_id"]: item for item in bm25}
    semantic_by_id = {item["chunk_id"]: item for item in semantic_ranked}
    bm25_weight = _bounded_float("BDBU_WEB_BM25_WEIGHT", 0.45, 0.0, 1.0)
    semantic_weight = _bounded_float("BDBU_WEB_EMBEDDING_WEIGHT", 0.55, 0.0, 1.0)
    if not semantic_by_id:
        bm25_weight, semantic_weight = 1.0, 0.0
    rrf_k = _bounded_int("BDBU_WEB_RRF_K", 60, 1, 1000)
    maximum = (bm25_weight + semantic_weight) / (rrf_k + 1)
    fused: list[dict] = []
    for chunk_id in dict.fromkeys([*bm25_by_id, *semantic_by_id]):
        lexical = bm25_by_id.get(chunk_id, {})
        semantic = semantic_by_id.get(chunk_id, {})
        item = {**lexical, **semantic}
        score = 0.0
        if lexical.get("bm25_rank"):
            score += bm25_weight / (rrf_k + int(lexical["bm25_rank"]))
        if semantic.get("semantic_rank"):
            score += semantic_weight / (rrf_k + int(semantic["semantic_rank"]))
        item["fusion_score"] = round(score / max(maximum, 1e-12), 6)
        item["relevance_pass"] = bool(
            lexical.get("bm25_rank") or semantic.get("semantic_rank")
        )
        fused.append(item)
    fused.sort(
        key=lambda item: (
            -float(item.get("fusion_score", 0)),
            int(item.get("source_rank") or 10**9),
            item["chunk_id"],
        )
    )

    per_source = 2 if mode == "quick" else 4
    selected_by_citation: dict[object, list[dict]] = {}
    for item in fused:
        bucket = selected_by_citation.setdefault(item.get("citation_id"), [])
        if len(bucket) < per_source:
            bucket.append(item)

    ranked_sources: list[dict] = []
    for source in sources:
        item = dict(source)
        minimum_fusion = _bounded_float("BDBU_WEB_MIN_FUSION_SCORE", 0.10, 0.0, 1.0)
        selected = [
            chunk for chunk in selected_by_citation.get(item.get("citation_id"), [])
            if chunk.get("relevance_pass") and float(chunk.get("fusion_score", 0)) >= minimum_fusion
        ]
        item["evidence_chunks"] = selected
        item["evidence_score"] = round(
            max((float(chunk.get("fusion_score", 0)) for chunk in selected), default=0.0), 6
        )
        status, reasons = _adoption(item)
        item["adoption_status"] = status
        item["adoption_reasons"] = reasons
        ranked_sources.append(item)
    ranked_sources.sort(
        key=lambda item: (
            item.get("adoption_status") == "adopted",
            float(item.get("evidence_score", 0)),
            int(item.get("quality_score") or 0),
        ),
        reverse=True,
    )
    return ranked_sources, {
        "status": "ready" if embedding_status in {"ready", "disabled"} else "degraded",
        "segmented_sources": sum(1 for source in sources if source.get("full_text")),
        "chunks": len(chunks),
        "bm25_candidates": len(bm25),
        "semantic_candidates": len(semantic_ranked),
        "fused_candidates": len(fused),
        "adopted_sources": sum(1 for source in ranked_sources if source["adoption_status"] == "adopted"),
        "segmentation_ms": round(segmentation_ms, 2),
        "bm25_ms": round(bm25_ms, 2),
        "embedding_status": embedding_status,
        "embedding_error": embedding_error,
        "embedding_audit": embedding_audit,
        "paragraph_index_status": index_status,
        "paragraph_index_error": index_error,
        "paragraph_index": index.stats() if index_status == "ready" else {},
        "paragraph_index_cache_hits": sum(
            1 for source in sources
            if any(
                chunk.get("paragraph_index_cache_hit")
                for chunk in chunks if chunk.get("citation_id") == source.get("citation_id")
            )
        ),
        "weights": {"bm25": bm25_weight, "embedding": semantic_weight, "rrf_k": rrf_k},
        "thresholds": {
            "lexical": minimum_lexical,
            "semantic": _bounded_float("BDBU_WEB_MIN_SEMANTIC_SCORE", 0.45, 0.0, 1.0),
            "fusion": _bounded_float("BDBU_WEB_MIN_FUSION_SCORE", 0.10, 0.0, 1.0),
        },
        "citation_verification_required": True,
        "pipeline": ["full_text_chunks", "bm25", "embedding_rrf", "quality_gate", "citation_validation"],
    }
