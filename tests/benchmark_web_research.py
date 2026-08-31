"""Repeatable BDBU web retrieval/citation benchmark with optional live-model TTFT."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bdbu_agent.web_evidence_index import WebEvidenceIndex
from src.bdbu_agent.web_retrieval import rank_web_evidence
from src.bdbu_agent.web_search import validate_citations


FIXTURE = ROOT / "tests/fixtures/bdbu_web_research_eval.json"


def _measure_ttft(prompt: str) -> float | None:
    base_url = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
    model = os.getenv("LOCAL_LLM_MODEL", "").strip()
    if not base_url or not model:
        return None
    client = OpenAI(
        base_url=base_url,
        api_key=os.getenv("LOCAL_LLM_API_KEY") or "local-no-key",
        timeout=180,
        max_retries=0,
    )
    started = time.perf_counter()
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        stream=True,
    )
    for event in stream:
        if event.choices and (event.choices[0].delta.content or ""):
            return round((time.perf_counter() - started) * 1000, 2)
    return None


def run(measure_ttft: bool = False) -> dict:
    cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
    results = []
    with tempfile.TemporaryDirectory(prefix="bdbu_web_eval_") as temp_name:
        index = WebEvidenceIndex(Path(temp_name) / "evidence.sqlite3")
        for case in cases:
            started = time.perf_counter()
            ranked, retrieval_audit = rank_web_evidence(
                case["sources"], [case["query"]], evidence_index=index
            )
            retrieval_ms = (time.perf_counter() - started) * 1000
            selected = " ".join(
                chunk["text"] for source in ranked for chunk in source.get("evidence_chunks", [])
            )
            recall = sum(term.casefold() in selected.casefold() for term in case["expected_terms"]) / len(case["expected_terms"])
            positive = validate_citations(case["supported_claim"], ranked, embedding_service=False)
            negative = validate_citations(case["rejected_claim"], ranked, embedding_service=False)
            results.append({
                "id": case["id"],
                "retrieval_recall": round(recall, 4),
                "citation_positive": positive["supported_sentences"] == 1,
                "citation_negative_rejected": negative["supported_sentences"] == 0,
                "retrieval_ms": round(retrieval_ms, 2),
                "ttft_ms": _measure_ttft(case["query"]) if measure_ttft else None,
                "audit": retrieval_audit,
            })
    ttfts = [item["ttft_ms"] for item in results if item["ttft_ms"] is not None]
    return {
        "cases": results,
        "retrieval_recall": round(statistics.mean(item["retrieval_recall"] for item in results), 4),
        "citation_accuracy": round(statistics.mean(
            (int(item["citation_positive"]) + int(item["citation_negative_rejected"])) / 2
            for item in results
        ), 4),
        "median_retrieval_ms": round(statistics.median(item["retrieval_ms"] for item in results), 2),
        "median_ttft_ms": round(statistics.median(ttfts), 2) if ttfts else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure-ttft", action="store_true")
    parser.add_argument("--output", default=str(ROOT / ".bdbu_data/web_research_benchmark.json"))
    arguments = parser.parse_args()
    load_dotenv(ROOT / ".env")
    report = run(arguments.measure_ttft)
    target = Path(arguments.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
