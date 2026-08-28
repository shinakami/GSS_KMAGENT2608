"""LlamaIndex BM25 candidate retrieval over the existing SQLite knowledge DB."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable

from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from .sqlite_utils import sqlite_connection


VALID_MODES = {"off", "shadow", "hybrid"}
DEFAULT_NATIVE_WEIGHT = 0.50
DEFAULT_BM25_WEIGHT = 0.50
DEFAULT_RRF_K = 60
DEFAULT_CANDIDATES = 80


def retrieval_mode(value: str | None = None) -> str:
    mode = str(value if value is not None else os.getenv("LOCAL_LLAMA_INDEX_MODE", "off")).strip().lower()
    return mode if mode in VALID_MODES else "off"


def _bounded_float(value: str | None, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value or default)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _bounded_int(value: str | None, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value or default)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _knowledge_id(path: str, chunk_no: int) -> str:
    digest = hashlib.sha256(f"{Path(path).resolve()}\0{chunk_no}".encode("utf-8")).hexdigest()
    return "K" + digest[:12].upper()


def _text_key(text: str) -> str:
    return re.sub(r"\s+", "", str(text)).casefold()[:1200]


class LlamaIndexRetrievalAdapter:
    """Build a cached BM25 retriever and fuse it with native ranked results.

    SQLite remains the source of truth.  Node IDs are the existing permanent
    ``K...`` IDs, and the original text is always read back from SQLite rather
    than from LlamaIndex's tokenized search representation.
    """

    def __init__(self, database: Path, *, tokenizer: Callable[[str], list[str]]):
        self.database = Path(database)
        self.tokenizer = tokenizer
        self.native_weight = _bounded_float(
            os.getenv("LOCAL_LLAMA_INDEX_NATIVE_WEIGHT"), DEFAULT_NATIVE_WEIGHT, 0.0, 1.0
        )
        self.bm25_weight = _bounded_float(
            os.getenv("LOCAL_LLAMA_INDEX_BM25_WEIGHT"), DEFAULT_BM25_WEIGHT, 0.0, 1.0
        )
        if self.native_weight + self.bm25_weight <= 0:
            self.native_weight, self.bm25_weight = DEFAULT_NATIVE_WEIGHT, DEFAULT_BM25_WEIGHT
        self.rrf_k = _bounded_int(os.getenv("LOCAL_LLAMA_INDEX_RRF_K"), DEFAULT_RRF_K, 1, 1000)
        self.candidate_count = _bounded_int(
            os.getenv("LOCAL_LLAMA_INDEX_BM25_CANDIDATES"), DEFAULT_CANDIDATES, 8, 500
        )
        default_log = self.database.with_name("retrieval_shadow.jsonl")
        self.audit_log = Path(os.getenv("LOCAL_LLAMA_INDEX_SHADOW_LOG", str(default_log)))
        self._lock = threading.RLock()
        self._signature = ""
        self._retriever: BM25Retriever | None = None
        self._records: dict[str, dict] = {}
        self.last_audit: dict = {}
        self.error = ""

    def _connect(self):
        return sqlite_connection(self.database, timeout=20)

    def _database_signature(self) -> str:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT path,sha256,index_version FROM files ORDER BY path"
            ).fetchall()
            chunk_count = int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        payload = json.dumps(
            ["bm25-node-v2-frequency-preserving", rows, chunk_count],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _build(self, signature: str) -> None:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT path,chunk_no,source,text,location,knowledge_id "
                "FROM chunks ORDER BY path,chunk_no"
            ).fetchall()
        records: dict[str, dict] = {}
        nodes: list[TextNode] = []
        for path, chunk_no, source, original_text, location, stored_knowledge_id in rows:
            knowledge_id = str(stored_knowledge_id or _knowledge_id(path, int(chunk_no)))
            search_text = " ".join(self.tokenizer(f"{source} {location} {original_text}"))
            records[knowledge_id] = {
                "knowledge_id": knowledge_id,
                "chunk_no": int(chunk_no),
                "source": str(source),
                "location": str(location or ""),
                "text": str(original_text),
            }
            nodes.append(
                TextNode(
                    id_=knowledge_id,
                    text=search_text or "__empty__",
                    metadata={"knowledge_id": knowledge_id},
                    excluded_llm_metadata_keys=["knowledge_id"],
                    excluded_embed_metadata_keys=["knowledge_id"],
                )
            )
        retriever = (
            BM25Retriever.from_defaults(
                nodes=nodes,
                similarity_top_k=min(self.candidate_count, len(nodes)),
                skip_stemming=True,
            )
            if nodes else None
        )
        # Publish the matching retriever/record snapshot while holding
        # ``_lock`` in _ensure_retriever. Readers keep these object references
        # even if a later refresh publishes a new snapshot.
        self._records = records
        self._retriever = retriever
        self._signature = signature

    def _ensure_retriever(self) -> tuple[BM25Retriever | None, dict[str, dict], bool]:
        signature = self._database_signature()
        with self._lock:
            rebuilt = signature != self._signature
            if rebuilt:
                self._build(signature)
            return self._retriever, self._records, rebuilt

    def prewarm(self) -> dict:
        """Build changed BM25 nodes during background knowledge preparation."""
        started = time.perf_counter()
        retriever, _records, rebuilt = self._ensure_retriever()
        return {
            "status": "ready",
            "index_rebuilt": rebuilt,
            "indexed_nodes": len(self._records),
            "prewarm_ms": round((time.perf_counter() - started) * 1000, 2),
            "available": retriever is not None,
        }

    def _bm25_results(self, queries: list[str]) -> tuple[list[dict], bool]:
        retriever, records, rebuilt = self._ensure_retriever()
        if retriever is None:
            return [], rebuilt
        merged: dict[str, dict] = {}
        for query in queries:
            tokenized_query = " ".join(self.tokenizer(query))
            if not tokenized_query:
                continue
            for rank, result in enumerate(retriever.retrieve(tokenized_query), 1):
                raw_score = float(result.score or 0.0)
                if raw_score <= 0:
                    continue
                knowledge_id = str(result.node.node_id)
                record = records.get(knowledge_id)
                if record is None:
                    continue
                previous = merged.get(knowledge_id)
                if previous is None:
                    merged[knowledge_id] = {
                        **record,
                        "score": round(raw_score / (1.0 + raw_score), 4),
                        "bm25_score": raw_score,
                        "bm25_rank": rank,
                        "matched_queries": [query],
                        "retrieval_backends": ["llamaindex-bm25"],
                    }
                else:
                    previous["bm25_rank"] = min(int(previous["bm25_rank"]), rank)
                    previous["bm25_score"] = max(float(previous["bm25_score"]), raw_score)
                    previous["score"] = round(
                        float(previous["bm25_score"]) / (1.0 + float(previous["bm25_score"])), 4
                    )
                    previous["matched_queries"] = list(
                        dict.fromkeys([*previous.get("matched_queries", []), query])
                    )
        ranked = sorted(
            merged.values(),
            key=lambda item: (-float(item["bm25_score"]), int(item["bm25_rank"]), item["knowledge_id"]),
        )
        for rank, item in enumerate(ranked, 1):
            item["bm25_rank"] = rank
        return ranked, rebuilt

    @staticmethod
    def _limit_results(
        ranked: list[dict],
        *,
        top_k: int,
        max_chars: int,
        per_source_limit: int,
    ) -> list[dict]:
        selected: list[dict] = []
        source_counts: dict[str, int] = {}
        seen_text: set[str] = set()
        total_chars = 0
        for item in ranked:
            source = str(item.get("source", ""))
            if source_counts.get(source, 0) >= max(1, per_source_limit):
                continue
            key = _text_key(item.get("text", ""))
            if key and key in seen_text:
                continue
            text_length = len(str(item.get("text", "")))
            if total_chars + text_length > max_chars:
                continue
            selected.append(item)
            source_counts[source] = source_counts.get(source, 0) + 1
            total_chars += text_length
            if key:
                seen_text.add(key)
            if len(selected) >= max(1, top_k):
                break
        return selected

    def fuse(
        self,
        queries: list[str],
        native_results: list[dict],
        *,
        top_k: int,
        max_chars: int,
        per_source_limit: int,
    ) -> tuple[list[dict], dict]:
        started = time.perf_counter()
        try:
            bm25_results, rebuilt = self._bm25_results(queries)
            self.error = ""
        except Exception as exc:
            self.error = str(exc)
            audit = {
                "status": "fallback",
                "error": self.error,
                "bm25_ms": round((time.perf_counter() - started) * 1000, 2),
            }
            self.last_audit = audit
            return self._limit_results(
                native_results,
                top_k=top_k,
                max_chars=max_chars,
                per_source_limit=per_source_limit,
            ), audit

        fused: dict[str, dict] = {}
        ranks: dict[str, dict[str, int]] = {}
        for rank, item in enumerate(native_results, 1):
            if self.native_weight <= 0:
                break
            knowledge_id = str(item.get("knowledge_id", ""))
            if not knowledge_id:
                continue
            fused[knowledge_id] = {
                **item,
                "retrieval_backends": list(dict.fromkeys([*item.get("retrieval_backends", []), "native"])),
            }
            ranks.setdefault(knowledge_id, {})["native"] = rank
        for rank, item in enumerate(bm25_results, 1):
            if self.bm25_weight <= 0:
                break
            knowledge_id = item["knowledge_id"]
            ranks.setdefault(knowledge_id, {})["bm25"] = rank
            if knowledge_id not in fused:
                fused[knowledge_id] = {
                    **item,
                    "bm25_confidence_score": float(item.get("score", 0.0)),
                }
            else:
                current = fused[knowledge_id]
                current["matched_queries"] = list(
                    dict.fromkeys([*current.get("matched_queries", []), *item.get("matched_queries", [])])
                )
                current["retrieval_backends"] = list(
                    dict.fromkeys([*current.get("retrieval_backends", []), "llamaindex-bm25"])
                )
                current["bm25_score"] = item.get("bm25_score", 0.0)
                current["bm25_confidence_score"] = float(item.get("score", 0.0))

        maximum_rrf = (self.native_weight + self.bm25_weight) / (self.rrf_k + 1)
        for knowledge_id, item in fused.items():
            item_ranks = ranks.get(knowledge_id, {})
            rrf_score = 0.0
            if "native" in item_ranks:
                rrf_score += self.native_weight / (self.rrf_k + item_ranks["native"])
            if "bm25" in item_ranks:
                rrf_score += self.bm25_weight / (self.rrf_k + item_ranks["bm25"])
            item["fusion_score"] = round(rrf_score / max(maximum_rrf, 1e-12), 6)
            native_score = float(item.get("score", 0.0)) if "native" in item_ranks else None
            bm25_confidence = float(item.get("bm25_confidence_score", 0.0))
            item["native_score"] = native_score
            # RRF is a ranking signal, not an evidence-confidence probability.
            # Preserve the native calibrated score where available; a BM25-only
            # candidate keeps its bounded raw-score transform.
            confidence = native_score if native_score is not None else bm25_confidence
            item["confidence_score"] = round(max(0.0, min(1.0, confidence)), 4)
            item["score"] = item["confidence_score"]

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -float(item.get("fusion_score", 0.0)),
                -float(item.get("score", 0.0)),
                str(item.get("source", "")),
                int(item.get("chunk_no", 0)),
            ),
        )
        selected = self._limit_results(
            ranked,
            top_k=top_k,
            max_chars=max_chars,
            per_source_limit=per_source_limit,
        )

        # Reserve one evidence-diversity slot for a strong BM25-only result.
        # Without this, weighted RRF cannot introduce any novel result when the
        # native list already fills top_k, defeating hybrid recall entirely.
        if top_k >= 4 and self.native_weight > 0 and self.bm25_weight > 0:
            selected_ids = {str(item.get("knowledge_id", "")) for item in selected}
            replacement = len(selected) - 1
            retained = selected[:replacement] if replacement >= 0 else []
            retained_counts: dict[str, int] = {}
            retained_keys: set[str] = set()
            retained_chars = 0
            for item in retained:
                source = str(item.get("source", ""))
                retained_counts[source] = retained_counts.get(source, 0) + 1
                retained_chars += len(str(item.get("text", "")))
                key = _text_key(item.get("text", ""))
                if key:
                    retained_keys.add(key)

            def admissible_novel(item: dict) -> bool:
                source = str(item.get("source", ""))
                key = _text_key(item.get("text", ""))
                text_length = len(str(item.get("text", "")))
                return (
                    "llamaindex-bm25" in item.get("retrieval_backends", [])
                    and "native" not in item.get("retrieval_backends", [])
                    and str(item.get("knowledge_id", "")) not in selected_ids
                    and retained_counts.get(source, 0) < max(1, per_source_limit)
                    and (not key or key not in retained_keys)
                    and retained_chars + text_length <= max_chars
                )

            novel = next((item for item in ranked if admissible_novel(item)), None)
            if novel is not None and replacement >= 0:
                selected[replacement] = novel
                selected.sort(
                    key=lambda item: (
                        -float(item.get("fusion_score", 0.0)),
                        str(item.get("source", "")),
                        int(item.get("chunk_no", 0)),
                    )
                )

        native_ids = [str(item.get("knowledge_id", "")) for item in native_results[:top_k]]
        bm25_ids = [str(item.get("knowledge_id", "")) for item in bm25_results[:top_k]]
        hybrid_ids = [str(item.get("knowledge_id", "")) for item in selected]
        native_set, bm25_set = set(native_ids), set(bm25_ids)
        audit = {
            "status": "ready",
            "index_rebuilt": rebuilt,
            "bm25_ms": round((time.perf_counter() - started) * 1000, 2),
            "native_count": len(native_results),
            "bm25_count": len(bm25_results),
            "hybrid_count": len(selected),
            "overlap_at_k": round(len(native_set & bm25_set) / max(1, min(top_k, len(native_set | bm25_set))), 4),
            "hybrid_change_ratio": round(len(set(native_ids) ^ set(hybrid_ids)) / max(1, len(set(native_ids) | set(hybrid_ids))), 4),
            "native_sources": len({str(item.get("source", "")) for item in native_results}),
            "hybrid_sources": len({str(item.get("source", "")) for item in selected}),
        }
        self.last_audit = audit
        return selected, audit

    def append_shadow_audit(self, audit: dict) -> None:
        """Append bounded JSONL telemetry without recording queries or source text."""
        try:
            self.audit_log.parent.mkdir(parents=True, exist_ok=True)
            if self.audit_log.exists() and self.audit_log.stat().st_size > 5_000_000:
                rotated = self.audit_log.with_suffix(".previous.jsonl")
                self.audit_log.replace(rotated)
            safe_fields = {
                "mode", "status", "native_ms", "bm25_ms", "index_rebuilt",
                "native_count", "bm25_count", "hybrid_count", "overlap_at_k",
                "hybrid_change_ratio", "native_sources", "hybrid_sources",
            }
            payload = {
                "timestamp": time.time(),
                **{key: value for key, value in audit.items() if key in safe_fields},
            }
            if audit.get("error"):
                payload["error_type"] = "llamaindex_fallback"
            with self.audit_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        except OSError:
            pass
