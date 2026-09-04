"""Deterministic paragraph-level grounding and knowledge coverage audits."""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

from .document_ir import DocumentIR


KNOWLEDGE_CITATION_RE = re.compile(r"\bK([0-9A-F]{12})\b", re.IGNORECASE)
KNOWLEDGE_CITATION_GROUP_RE = re.compile(
    r"\[(?=[^\]]*\bK[0-9A-F]{12}\b)[^\]]+\]", re.IGNORECASE
)
WEB_CITATION_RE = re.compile(r"\[S(\d+)\]", re.IGNORECASE)
SECTION_RE = re.compile(r"\[\[SECTION:([^\]]+)\]\]", re.IGNORECASE)
FACT_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:"
    r"\d{4}(?:[/-]\d{1,2}[/-]\d{1,2}|年\d{1,2}月\d{1,2}日)|"
    r"[vV]\d+(?:\.\d+)+|"
    r"[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*|"
    r"\d+(?:\.\d+)?(?:%|％|毫秒|秒|分鐘|小時|天|筆|個|次|年|月|日|"
    r"TB/s|GB/s|MB/s|TB|GB|MB|KB|GHz|MHz|kW|W|V|A)?"
    r")(?![0-9A-Za-z])",
    re.IGNORECASE,
)


def _terms(text: str) -> set[str]:
    latin = re.findall(r"[a-z0-9_./+-]{2,}", str(text).lower())
    chinese = re.findall(r"[\u4e00-\u9fff]{2,}", str(text))
    bigrams = {token[index:index + 2] for token in chinese for index in range(len(token) - 1)}
    return set(latin) | bigrams


def knowledge_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"### [{item['knowledge_id']}] {item['source']}（片段 {int(item.get('chunk_no', 0)) + 1}"
        f"{('；' + str(item.get('location'))) if item.get('location') else ''}）\n"
        f"{item['text']}"
        for item in chunks
    )


def _knowledge_ids(text: str) -> set[str]:
    return {"K" + value.upper() for value in KNOWLEDGE_CITATION_RE.findall(str(text))}


def _without_knowledge_citations(text: str) -> str:
    return KNOWLEDGE_CITATION_GROUP_RE.sub("", str(text))


def extract_facts(text: str) -> set[str]:
    normalized = re.sub(
        r"(?<=\d)\s+(?=(?:%|％|毫秒|秒|分鐘|小時|天|筆|個|次|年|月|日|"
        r"TB/s|GB/s|MB/s|TB|GB|MB|KB|GHz|MHz|kW|W|V|A)(?![A-Za-z]))",
        "",
        str(text),
    )
    return {item.casefold() for item in FACT_RE.findall(normalized)}


def reconcile_document_ir_sources(
    document: DocumentIR,
    chunks: list[dict],
    *,
    allowed_ids: Iterable[str] | None = None,
) -> dict:
    """Scope citations to supplied evidence and add only unambiguous matches.

    Local models occasionally invent syntactically valid K IDs or omit an ID
    after correctly paraphrasing one supplied chunk. Out-of-scope IDs are
    removed. A missing paragraph citation is restored only when one available
    chunk has strong lexical overlap, supports every concrete fact, and wins by
    a clear margin. This reduces model repair calls without manufacturing
    evidence or weakening the subsequent grounding audit.
    """
    chunk_map = {
        str(item.get("knowledge_id") or "").upper(): item
        for item in chunks
        if re.fullmatch(r"K[0-9A-F]{12}", str(item.get("knowledge_id") or ""), re.I)
    }
    allowed = (
        {str(item).upper() for item in allowed_ids}
        if allowed_ids is not None
        else set(chunk_map)
    ) & set(chunk_map)
    removed: list[dict[str, str]] = []
    inferred: list[dict[str, str | float]] = []
    for section in document.sections:
        for block in section.blocks:
            scoped: list[str] = []
            for source_id in block.source_ids:
                normalized = str(source_id).upper()
                if normalized in allowed:
                    if normalized not in scoped:
                        scoped.append(normalized)
                else:
                    removed.append({
                        "section_id": section.section_id,
                        "block_id": block.block_id,
                        "source_id": normalized,
                    })
            block.source_ids = scoped
            if block.source_ids or block.type not in {"paragraph", "list_item"}:
                continue
            claim = str(block.text or "").strip()
            claim_terms = _terms(claim)
            if len(claim_terms) < 3:
                continue
            claim_facts = extract_facts(claim)
            ranked: list[tuple[float, str]] = []
            for knowledge_id in sorted(allowed):
                source_text = str(chunk_map[knowledge_id].get("text") or "")
                if claim_facts - extract_facts(source_text):
                    continue
                source_terms = _terms(source_text)
                overlap = len(claim_terms & source_terms) / max(1, min(len(claim_terms), 12))
                ranked.append((overlap, knowledge_id))
            ranked.sort(reverse=True)
            if not ranked:
                continue
            best_score, best_id = ranked[0]
            second_score = ranked[1][0] if len(ranked) > 1 else 0.0
            if best_score < 0.55 or (len(ranked) > 1 and best_score - second_score < 0.15):
                continue
            block.source_ids = [best_id]
            inferred.append({
                "section_id": section.section_id,
                "block_id": block.block_id,
                "source_id": best_id,
                "term_overlap": round(best_score, 3),
            })
    result = {
        "allowed_sources": len(allowed),
        "removed_out_of_scope": len(removed),
        "inferred_unambiguous": len(inferred),
        "removed": removed,
        "inferred": inferred,
    }
    document.metadata["evidence_reconciliation"] = result
    return result


def _claim_units(content: str) -> list[dict]:
    section_id = "document"
    units: list[dict] = []
    in_table = False
    table_header_seen = False
    for raw_line in str(content).replace("\r\n", "\n").split("\n"):
        line = raw_line.strip()
        marker = SECTION_RE.fullmatch(line)
        if marker:
            section_id = marker.group(1)
            continue
        if re.fullmatch(r"\[\[TABLE:[^\]]+\]\]", line, re.IGNORECASE):
            in_table = True
            table_header_seen = False
            continue
        if re.fullmatch(r"\[\[END_TABLE\]\]", line, re.IGNORECASE):
            in_table = False
            table_header_seen = False
            continue
        if not line or line.startswith(("#", "<<<", "[[")):
            continue
        if "|" in line:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in cells):
                continue
            if in_table and not table_header_seen:
                table_header_seen = True
                continue
            line = "；".join(cell for cell in cells if cell)
            if not line:
                continue
        sentences: list[str] = []
        for fragment in re.split(r"(?<=[。！？!?])(?=\S)", line):
            fragment = fragment.strip()
            if sentences and KNOWLEDGE_CITATION_GROUP_RE.fullmatch(fragment):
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
    supported = inferred = uncited = invalid = weak = 0
    for unit in units:
        ids = _knowledge_ids(unit["text"])
        missing = sorted(ids - set(chunk_map))
        claim_terms = _terms(_without_knowledge_citations(unit["text"]))
        claim_facts = extract_facts(unit["text"])
        overlaps = []
        supported_facts: set[str] = set()
        for knowledge_id in sorted(ids & set(chunk_map)):
            source_text = str(chunk_map[knowledge_id].get("text", ""))
            source_terms = _terms(source_text)
            overlap = len(claim_terms & source_terms) / max(1, min(len(claim_terms), 12))
            overlaps.append(round(overlap, 3))
            supported_facts.update(extract_facts(source_text))
        fact_mismatches = sorted(claim_facts - supported_facts) if ids else []
        citation_mode = "explicit" if ids else "none"
        best_id = ""
        if missing:
            status = "invalid_citation"
            invalid += 1
        elif not ids:
            inferred_candidates = []
            for knowledge_id, chunk in chunk_map.items():
                source_terms = _terms(chunk.get("text", ""))
                overlap = len(claim_terms & source_terms) / max(1, min(len(claim_terms), 12))
                inferred_candidates.append((overlap, knowledge_id))
            best_overlap, best_id = max(inferred_candidates, default=(0.0, ""))
            if best_id and best_overlap >= 0.35:
                overlaps = [round(best_overlap, 3)]
                status = "uncited_possible_match"
                citation_mode = "inferred"
                inferred += 1
                uncited += 1
            else:
                status = "uncited"
                uncited += 1
        elif max(overlaps or [0.0]) < 0.12 or fact_mismatches:
            status = "weak_support"
            weak += 1
        else:
            status = "supported"
            supported += 1
            section_stats[unit["section_id"]] += 1
        cited_ids.update(ids)
        details.append({
            **unit,
            "status": status,
            "knowledge_ids": sorted(ids),
            "missing_ids": missing,
            "term_overlap": max(overlaps or [0.0]),
            "citation_mode": citation_mode,
            "suggested_knowledge_id": best_id if citation_mode == "inferred" else "",
            "fact_mismatches": fact_mismatches,
        })

    expected = list(dict.fromkeys(expected_sections or []))
    covered_sections = [section for section in expected if section_stats[section] > 0]
    missing_sections = [section for section in expected if section_stats[section] == 0]
    used_sources = sorted({chunk_map[item]["source"] for item in cited_ids if item in chunk_map})
    return {
        "status": "pass" if not (uncited or invalid or weak or missing_sections) else "needs_review",
        "available_chunks": len(chunks),
        "available_sources": len({item.get('source') for item in chunks}),
        "claim_units": len(units),
        "supported_claims": supported,
        "inferred_support_claims": inferred,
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


def merge_knowledge_audits(audits: Iterable[dict], chunks: list[dict]) -> dict:
    """Merge independently generated chapter audits without exposing K IDs in files."""
    items = [item for item in audits if isinstance(item, dict)]
    expected_sections = list(dict.fromkeys(
        section
        for item in items
        for section in (
            item.get("covered_sections", []) + item.get("missing_sections", [])
        )
    ))
    covered_sections = list(dict.fromkeys(
        section for item in items for section in item.get("covered_sections", [])
    ))
    missing_sections = [section for section in expected_sections if section not in covered_sections]
    cited_ids = {
        knowledge_id
        for item in items
        for detail in item.get("details", [])
        for knowledge_id in detail.get("knowledge_ids", [])
    }
    available_ids = {str(chunk.get("knowledge_id", "")) for chunk in chunks}
    used_sources = sorted({
        str(chunk.get("source", ""))
        for chunk in chunks
        if str(chunk.get("knowledge_id", "")) in cited_ids and chunk.get("source")
    })
    total = lambda key: sum(int(item.get(key, 0) or 0) for item in items)
    uncited = total("uncited_claims")
    invalid = total("invalid_citations")
    weak = total("weak_support_claims")
    return {
        "status": "pass" if not (uncited or invalid or weak or missing_sections) else "needs_review",
        "available_chunks": len(available_ids),
        "available_sources": len({chunk.get("source") for chunk in chunks if chunk.get("source")}),
        "claim_units": total("claim_units"),
        "supported_claims": total("supported_claims"),
        "inferred_support_claims": total("inferred_support_claims"),
        "uncited_claims": uncited,
        "invalid_citations": invalid,
        "weak_support_claims": weak,
        "cited_chunks": len(cited_ids & available_ids),
        "unused_chunks": len(available_ids - cited_ids),
        "used_sources": used_sources,
        "expected_sections": len(expected_sections),
        "covered_sections": covered_sections,
        "missing_sections": missing_sections,
        "coverage_ratio": round(len(covered_sections) / max(1, len(expected_sections)), 4)
        if expected_sections else None,
        "details": [detail for item in items for detail in item.get("details", [])],
        "chapter_audits": items,
    }
