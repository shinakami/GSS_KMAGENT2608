"""Deterministic paragraph-level grounding and knowledge coverage audits."""

from __future__ import annotations

import re
from collections import Counter


KNOWLEDGE_CITATION_RE = re.compile(r"\[K([0-9A-F]{12})\]", re.IGNORECASE)
WEB_CITATION_RE = re.compile(r"\[S(\d+)\]", re.IGNORECASE)
SECTION_RE = re.compile(r"\[\[SECTION:([^\]]+)\]\]", re.IGNORECASE)


def _terms(text: str) -> set[str]:
    latin = re.findall(r"[a-z0-9_./+-]{2,}", str(text).lower())
    chinese = re.findall(r"[\u4e00-\u9fff]{2,}", str(text))
    bigrams = {token[index:index + 2] for token in chinese for index in range(len(token) - 1)}
    return set(latin) | bigrams


def knowledge_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"### [{item['knowledge_id']}] {item['source']}（片段 {int(item.get('chunk_no', 0)) + 1}）\n"
        f"{item['text']}"
        for item in chunks
    )


def _claim_units(content: str) -> list[dict]:
    section_id = "document"
    units: list[dict] = []
    for raw_line in str(content).replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        marker = SECTION_RE.fullmatch(line)
        if marker:
            section_id = marker.group(1)
            continue
        if not line or line.startswith(("#", "<<<", "[[TABLE:", "[[IMAGE:")):
            continue
        sentences: list[str] = []
        for fragment in re.split(r"(?<=[。！？!?])(?=\S)", line):
            fragment = fragment.strip()
            if sentences and re.fullmatch(r"(?:\[K[0-9A-F]{12}\])+", fragment, re.IGNORECASE):
                sentences[-1] += fragment
            elif fragment:
                sentences.append(fragment)
        for sentence in sentences:
            sentence = sentence.strip()
            if len(re.sub(r"\[[KS][^\]]+\]", "", sentence)) < 8:
                continue
            units.append({"section_id": section_id, "text": sentence})
    return units


def audit_knowledge_grounding(
    content: str,
    chunks: list[dict],
    expected_sections: list[str] | None = None,
) -> dict:
    """Check citations, lexical support, source use, and section coverage.

    This is deliberately conservative. It never claims semantic entailment; it
    reports whether a paragraph cites an available chunk and shares enough
    concrete terminology with that chunk to be reviewable.
    """
    chunk_map = {str(item.get("knowledge_id", "")).upper(): item for item in chunks}
    units = _claim_units(content)
    details = []
    cited_ids: set[str] = set()
    section_stats: Counter[str] = Counter()
    supported = uncited = invalid = weak = 0
    for unit in units:
        ids = {"K" + value.upper() for value in KNOWLEDGE_CITATION_RE.findall(unit["text"])}
        cited_ids.update(ids)
        missing = sorted(ids - set(chunk_map))
        claim_terms = _terms(KNOWLEDGE_CITATION_RE.sub("", unit["text"]))
        overlaps = []
        for knowledge_id in sorted(ids & set(chunk_map)):
            source_terms = _terms(chunk_map[knowledge_id].get("text", ""))
            overlap = len(claim_terms & source_terms) / max(1, min(len(claim_terms), 12))
            overlaps.append(round(overlap, 3))
        if missing:
            status = "invalid_citation"
            invalid += 1
        elif not ids:
            status = "uncited"
            uncited += 1
        elif max(overlaps or [0.0]) < 0.12:
            status = "weak_support"
            weak += 1
        else:
            status = "supported"
            supported += 1
            section_stats[unit["section_id"]] += 1
        details.append({
            **unit,
            "status": status,
            "knowledge_ids": sorted(ids),
            "missing_ids": missing,
            "term_overlap": max(overlaps or [0.0]),
        })

    expected = list(dict.fromkeys(expected_sections or []))
    covered_sections = [section for section in expected if section_stats[section] > 0]
    missing_sections = [section for section in expected if section_stats[section] == 0]
    used_sources = sorted({chunk_map[item]["source"] for item in cited_ids if item in chunk_map})
    return {
        "status": "pass" if not (uncited or invalid or missing_sections) else "needs_review",
        "available_chunks": len(chunks),
        "available_sources": len({item.get('source') for item in chunks}),
        "claim_units": len(units),
        "supported_claims": supported,
        "uncited_claims": uncited,
        "invalid_citations": invalid,
        "weak_support_claims": weak,
        "cited_chunks": len(cited_ids & set(chunk_map)),
        "unused_chunks": len(set(chunk_map) - cited_ids),
        "used_sources": used_sources,
        "expected_sections": len(expected),
        "covered_sections": covered_sections,
        "missing_sections": missing_sections,
        "coverage_ratio": round(len(covered_sections) / max(1, len(expected)), 4) if expected else None,
        "details": details,
    }
