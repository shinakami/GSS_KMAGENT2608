"""Incremental FTS5 + semantic-vector knowledge index.

The deterministic hashed vector remains as an offline fallback.  A real
embedding index is enabled only when ``LOCAL_EMBEDDING_MODEL`` is configured.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
from pathlib import Path

from .document_loader import _terms, extract_text, make_chunks
from .embedding_service import shared_embedding_service


VECTOR_DIMENSIONS = 384
INDEX_FORMAT_VERSION = 3
DEFAULT_EMBEDDING_MAX_CHARS = 1200
DEFAULT_EMBEDDING_BATCH_SIZE = 8


def _bounded_int(value: str | None, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value or default)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _normalize_openai_base_url(value: str | None) -> str:
    base_url = str(value or "").strip().rstrip("/")
    if re.fullmatch(r"https?://[^/]+", base_url, flags=re.IGNORECASE):
        return base_url + "/v1"
    return base_url


def _split_embedding_text(text: str, max_chars: int) -> list[str]:
    """Split long embedding inputs without dropping content.

    The local embedding gateway rejects a single input around 1,700 Chinese
    characters.  Prefer paragraph or sentence boundaries, then fall back to a
    hard character boundary so every source character still participates in
    the pooled chunk vector.
    """
    remaining = str(text or "").strip()
    if not remaining:
        return [""]
    segments: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        floor = max(1, int(max_chars * 0.6))
        split_at = max(
            window.rfind("\n", floor),
            window.rfind("。", floor),
            window.rfind("；", floor),
            window.rfind("!", floor),
            window.rfind("?", floor),
        )
        if split_at < floor:
            split_at = max_chars
        else:
            split_at += 1
        segment = remaining[:split_at].strip()
        if segment:
            segments.append(segment)
        remaining = remaining[split_at:].strip()
    if remaining:
        segments.append(remaining)
    return segments or [""]


def _search_terms(text: str) -> list[str]:
    """Create tokenizer-independent terms, including Chinese bigrams."""
    terms = set(_terms(text))
    terms.update(re.findall(r"[\u4e00-\u9fff]", text))
    return sorted(term for term in terms if term.strip())


def _vectorize(text: str) -> dict[str, float]:
    buckets: dict[int, float] = {}
    for term in _search_terms(text):
        digest = hashlib.sha256(term.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % VECTOR_DIMENSIONS
        sign = 1.0 if digest[4] & 1 else -1.0
        buckets[bucket] = buckets.get(bucket, 0.0) + sign
    norm = math.sqrt(sum(value * value for value in buckets.values())) or 1.0
    return {str(key): value / norm for key, value in buckets.items()}


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(key, 0.0) for key, value in left.items())


def _dense_cosine(left: list[float], right: list[float]) -> float:
    if not left or len(left) != len(right):
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left)) or 1.0
    right_norm = math.sqrt(sum(value * value for value in right)) or 1.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _knowledge_id(path: str, chunk_no: int) -> str:
    """Return a stable, human-citable ID for one indexed knowledge chunk."""
    digest = hashlib.sha256(f"{Path(path).resolve()}\0{chunk_no}".encode("utf-8")).hexdigest()
    return "K" + digest[:12].upper()


def _chunk_location(text: str) -> str:
    """Return a compact structural locator carried by extracted document text."""
    patterns = (
        r"\[章節：([^\]]+)\]",
        r"\[第\s*(\d+)\s*頁\]",
        r"\[投影片\s*(\d+)\]",
        r"\[工作表：([^\]]+)\]",
        r"\[表格\s*(\d+)[^\]]*\]",
    )
    values = []
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            values.append(match.group(0).strip("[]"))
    return " / ".join(values[:2])


class KnowledgeIndex:
    def __init__(
        self,
        database: Path,
        *,
        embedding_model: str | None = None,
        embedding_base_url: str | None = None,
        embedding_api_key: str | None = None,
    ):
        self.database = Path(database)
        self.embedding_model = (embedding_model or os.getenv("LOCAL_EMBEDDING_MODEL", "")).strip()
        self.embedding_base_url = _normalize_openai_base_url(
            embedding_base_url or os.getenv("LOCAL_EMBEDDING_BASE_URL") or os.getenv("LOCAL_LLM_BASE_URL", "")
        )
        self.embedding_api_key = embedding_api_key or os.getenv("LOCAL_EMBEDDING_API_KEY") or os.getenv("LOCAL_LLM_API_KEY", "")
        self.embedding_max_chars = _bounded_int(
            os.getenv("LOCAL_EMBEDDING_MAX_CHARS"), DEFAULT_EMBEDDING_MAX_CHARS, 256, 8000
        )
        self.embedding_batch_size = _bounded_int(
            os.getenv("LOCAL_EMBEDDING_BATCH_SIZE"), DEFAULT_EMBEDDING_BATCH_SIZE, 1, 64
        )
        # Kept as an injection seam for tests and private deployments.
        self._embedding_client = None
        self._embedding_service = (
            shared_embedding_service(
                model=self.embedding_model,
                base_url=self.embedding_base_url,
                api_key=self.embedding_api_key,
                cache_database=self.database.with_name("embedding_cache.sqlite3"),
                batch_size=self.embedding_batch_size,
            )
            if self.embedding_model else None
        )
        self.embedding_last_audit: dict = {}
        self.embedding_error = ""
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS files(
                    path TEXT PRIMARY KEY, source TEXT NOT NULL, size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL,
                    index_version INTEGER NOT NULL DEFAULT 0
                )"""
            )
            file_columns = {row[1] for row in connection.execute("PRAGMA table_info(files)")}
            if "index_version" not in file_columns:
                connection.execute("ALTER TABLE files ADD COLUMN index_version INTEGER NOT NULL DEFAULT 0")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunks(
                    path TEXT NOT NULL, chunk_no INTEGER NOT NULL, source TEXT NOT NULL,
                    text TEXT NOT NULL, terms_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL DEFAULT '{}',
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT NOT NULL DEFAULT '',
                    location TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY(path, chunk_no)
                )"""
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(chunks)")}
            if "vector_json" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN vector_json TEXT NOT NULL DEFAULT '{}'")
            if "embedding_json" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN embedding_json TEXT NOT NULL DEFAULT '[]'")
            if "embedding_model" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN embedding_model TEXT NOT NULL DEFAULT ''")
            if "location" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN location TEXT NOT NULL DEFAULT ''")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
            connection.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    path UNINDEXED, chunk_no UNINDEXED, source UNINDEXED, text, search_terms,
                    tokenize='unicode61'
                )"""
            )
            self._repair_indexes(connection)

    @property
    def embedding_backend(self) -> str:
        if not self.embedding_model:
            return "offline-hash-fallback"
        if self.embedding_error:
            return "embedding-error-fallback"
        return f"openai-compatible:{self.embedding_model}"

    def embedding_status(self) -> dict:
        """Expose the active retrieval backend and indexed-vector coverage."""
        with self._lock, self._connect() as connection:
            total = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            semantic = connection.execute(
                """SELECT COUNT(*) FROM chunks
                   WHERE embedding_model=? AND embedding_json<>'[]'""",
                (self.embedding_model,),
            ).fetchone()[0] if self.embedding_model else 0
            sample = connection.execute(
                """SELECT embedding_json FROM chunks
                   WHERE embedding_model=? AND embedding_json<>'[]' LIMIT 1""",
                (self.embedding_model,),
            ).fetchone() if self.embedding_model else None
        dimensions = len(json.loads(sample[0])) if sample else 0
        ann_threshold = _bounded_int(os.getenv("LOCAL_VECTOR_ANN_THRESHOLD"), 5000, 1000, 1_000_000)
        return {
            "backend": self.embedding_backend,
            "model": self.embedding_model,
            "configured": bool(self.embedding_model),
            "error": self.embedding_error,
            "total_chunks": total,
            "semantic_chunks": semantic,
            "coverage_ratio": round(semantic / max(1, total), 4),
            "dimensions": dimensions,
            "query_cache": dict(self.embedding_last_audit),
            "vector_index": {
                "backend": "exact-cosine",
                "ann_threshold": ann_threshold,
                "ann_recommended": total >= ann_threshold,
                "message": (
                    "目前資料量適合精確向量搜尋"
                    if total < ann_threshold
                    else "資料量已達 ANN 升級門檻；可安裝 sqlite-vec/FAISS 後切換近似索引"
                ),
            },
        }

    def rebuild_embeddings(self) -> dict:
        """Atomically rebuild dense vectors; retain the old index on failure."""
        if not self.embedding_model:
            return {**self.embedding_status(), "status": "skipped", "message": "LOCAL_EMBEDDING_MODEL 未設定"}
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT path,chunk_no,text FROM chunks ORDER BY path,chunk_no"
            ).fetchall()
        vectors = self._embed_many([row[2] for row in rows], force_refresh=True)
        if vectors is None:
            return {
                **self.embedding_status(),
                "status": "failed_preserved",
                "message": self.embedding_error or "embedding endpoint returned no vectors",
            }
        dimensions = {len(vector) for vector in vectors}
        if len(vectors) != len(rows) or len(dimensions) > 1 or (vectors and next(iter(dimensions)) == 0):
            self.embedding_error = "embedding vectors have inconsistent dimensions"
            return {
                **self.embedding_status(),
                "status": "failed_preserved",
                "message": self.embedding_error,
            }
        payloads = [json.dumps(vector, separators=(",", ":")) for vector in vectors]
        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for (path, chunk_no, _text), payload in zip(rows, payloads):
                connection.execute(
                    """UPDATE chunks SET embedding_json=?,embedding_model=?
                       WHERE path=? AND chunk_no=?""",
                    (payload, self.embedding_model, path, chunk_no),
                )
            connection.commit()
        return {**self.embedding_status(), "status": "rebuilt", "message": "semantic index rebuilt"}

    def _embed_many(self, texts: list[str], *, force_refresh: bool = False) -> list[list[float]] | None:
        if not self.embedding_model or not texts:
            return None
        try:
            segments: list[tuple[int, str]] = []
            for text_index, source_text in enumerate(texts):
                segments.extend(
                    (text_index, segment)
                    for segment in _split_embedding_text(source_text, self.embedding_max_chars)
                )
            if self._embedding_service is None:
                raise ValueError("embedding service is not configured")
            segment_vectors, service_audit = self._embedding_service.embed_many(
                [segment for _text_index, segment in segments],
                client_override=self._embedding_client,
                force_refresh=force_refresh,
            )
            self.embedding_last_audit = {
                **service_audit,
                "source_texts": len(texts),
                "segments": len(segments),
            }
            if len(segment_vectors) != len(segments):
                raise ValueError("embedding endpoint returned an unexpected vector count")

            dimensions = {len(vector) for vector in segment_vectors}
            if len(dimensions) != 1 or not dimensions or next(iter(dimensions)) == 0:
                raise ValueError("embedding vectors have inconsistent dimensions")
            dimension = next(iter(dimensions))
            sums = [[0.0] * dimension for _ in texts]
            weights = [0.0] * len(texts)
            for (text_index, segment), vector in zip(segments, segment_vectors):
                weight = float(max(1, len(segment)))
                weights[text_index] += weight
                for position, value in enumerate(vector):
                    sums[text_index][position] += float(value) * weight

            vectors: list[list[float]] = []
            for accumulator, total_weight in zip(sums, weights):
                pooled = [value / max(1.0, total_weight) for value in accumulator]
                norm = math.sqrt(sum(value * value for value in pooled)) or 1.0
                vectors.append([value / norm for value in pooled])
            self.embedding_error = ""
            return vectors
        except Exception as exc:  # Endpoint support is optional; lexical retrieval must remain usable.
            self.embedding_error = str(exc)
            return None

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=20)

    @staticmethod
    def _repair_indexes(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT path,chunk_no,source,text,vector_json,location FROM chunks"
        ).fetchall()
        fts_count = connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        needs_fts = fts_count != len(rows)
        if needs_fts:
            connection.execute("DELETE FROM chunks_fts")
        for path, chunk_no, source, text, vector_json, location in rows:
            if not vector_json or vector_json == "{}":
                connection.execute(
                    "UPDATE chunks SET vector_json=? WHERE path=? AND chunk_no=?",
                    (json.dumps(_vectorize(text), separators=(",", ":")), path, chunk_no),
                )
            if not location:
                connection.execute(
                    "UPDATE chunks SET location=? WHERE path=? AND chunk_no=?",
                    (_chunk_location(text), path, chunk_no),
                )
            if needs_fts:
                connection.execute(
                    "INSERT INTO chunks_fts(path,chunk_no,source,text,search_terms) VALUES(?,?,?,?,?)",
                    (path, chunk_no, source, text, " ".join(_search_terms(text))),
                )

    def refresh(self, folder: Path) -> dict:
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        current = {str(path.resolve()): path for path in folder.iterdir() if path.is_file()}
        changed = 0
        removed = 0
        errors: list[dict] = []
        # Only SQLite mutations hold the lock. File extraction and remote
        # embedding calls run outside it so chat queries stay responsive.
        with self._lock, self._connect() as connection:
            stored = {
                row[0]: {"size": row[1], "mtime_ns": row[2], "sha256": row[3], "index_version": row[4]}
                for row in connection.execute("SELECT path,size,mtime_ns,sha256,index_version FROM files")
            }
            for missing in set(stored) - set(current):
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (missing,))
                connection.execute("DELETE FROM chunks WHERE path=?", (missing,))
                connection.execute("DELETE FROM files WHERE path=?", (missing,))
                removed += 1
            connection.commit()

        for path_key, path in current.items():
            stat = path.stat()
            previous = stored.get(path_key)
            force_reembed = False
            if (
                previous
                and previous["index_version"] == INDEX_FORMAT_VERSION
                and previous["size"] == stat.st_size
                and previous["mtime_ns"] == stat.st_mtime_ns
            ):
                if not self.embedding_model:
                    continue
                with self._lock, self._connect() as connection:
                    missing_embedding = connection.execute(
                        "SELECT COUNT(*) FROM chunks WHERE path=? AND (embedding_model<>? OR embedding_json='[]')",
                        (path_key, self.embedding_model),
                    ).fetchone()[0]
                if not missing_embedding:
                    continue
                force_reembed = True
            try:
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
            except OSError as exc:
                errors.append({"source": path.name, "stage": "read", "error": str(exc)})
                continue
            if (
                previous
                and previous["index_version"] == INDEX_FORMAT_VERSION
                and previous["sha256"] == digest
                and not force_reembed
            ):
                with self._lock, self._connect() as connection:
                    connection.execute(
                        "UPDATE files SET size=?,mtime_ns=? WHERE path=?",
                        (stat.st_size, stat.st_mtime_ns, path_key),
                    )
                continue
            try:
                chunks = make_chunks(extract_text(path), path.name)
                if not chunks:
                    raise ValueError("文件沒有可索引文字")
            except Exception as exc:
                errors.append({"source": path.name, "stage": "extract", "error": str(exc)})
                continue
            dense_vectors = self._embed_many([chunk["text"] for chunk in chunks])
            if force_reembed and self.embedding_model and dense_vectors is None:
                errors.append({
                    "source": path.name,
                    "stage": "embedding",
                    "error": self.embedding_error or "embedding service returned no vectors",
                })
                continue
            prepared_rows = []
            for index, chunk in enumerate(chunks):
                terms = _search_terms(chunk["text"])
                dense = dense_vectors[index] if dense_vectors else []
                prepared_rows.append({
                    "index": index,
                    "text": chunk["text"],
                    "terms": terms,
                    "vector_json": json.dumps(_vectorize(chunk["text"]), separators=(",", ":")),
                    "embedding_json": json.dumps(dense, separators=(",", ":")),
                    "embedding_model": self.embedding_model if dense else "",
                    "location": _chunk_location(chunk["text"]),
                })

            with self._lock, self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (path_key,))
                connection.execute("DELETE FROM chunks WHERE path=?", (path_key,))
                for row in prepared_rows:
                    connection.execute(
                        """INSERT INTO chunks(path,chunk_no,source,text,terms_json,vector_json,
                           embedding_json,embedding_model,location) VALUES(?,?,?,?,?,?,?,?,?)""",
                        (
                            path_key, row["index"], path.name, row["text"],
                            json.dumps(row["terms"], ensure_ascii=False), row["vector_json"],
                            row["embedding_json"], row["embedding_model"], row["location"],
                        ),
                    )
                    connection.execute(
                        "INSERT INTO chunks_fts(path,chunk_no,source,text,search_terms) VALUES(?,?,?,?,?)",
                        (path_key, row["index"], path.name, row["text"], " ".join(row["terms"])),
                    )
                connection.execute(
                    """INSERT INTO files(path,source,size,mtime_ns,sha256,index_version) VALUES(?,?,?,?,?,?)
                       ON CONFLICT(path) DO UPDATE SET source=excluded.source,size=excluded.size,
                       mtime_ns=excluded.mtime_ns,sha256=excluded.sha256,
                       index_version=excluded.index_version""",
                    (path_key, path.name, stat.st_size, stat.st_mtime_ns, digest, INDEX_FORMAT_VERSION),
                )
                connection.commit()
            changed += 1

        with self._lock, self._connect() as connection:
            file_count = connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {
            "changed": changed,
            "removed": removed,
            "files": file_count,
            "chunks": chunk_count,
            "errors": errors,
        }

    def search(
        self,
        query: str,
        top_k: int = 12,
        max_chars: int = 60000,
        *,
        min_score: float = 0.02,
        candidate_limit: int | None = None,
        _dense_query_override: list[float] | None = None,
    ) -> list[dict]:
        terms = _search_terms(query)
        if not terms:
            return []
        query_vector = _vectorize(query)
        if _dense_query_override is not None:
            dense_query = list(_dense_query_override)
        else:
            dense_query_result = self._embed_many([query])
            dense_query = dense_query_result[0] if dense_query_result else []
        candidate_limit = candidate_limit or max(100, max(1, top_k) * 20)
        match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms[:80])
        with self._lock, self._connect() as connection:
            try:
                fts_rows = connection.execute(
                    """SELECT path,chunk_no,bm25(chunks_fts) AS rank
                       FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?""",
                    (match_query, candidate_limit),
                ).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            fts_scores = {
                (path, chunk_no): 1.0 / (1.0 + abs(float(rank)))
                for path, chunk_no, rank in fts_rows
            }
            if fts_scores and not dense_query:
                clauses = " OR ".join("(path=? AND chunk_no=?)" for _ in fts_scores)
                parameters = [value for key in fts_scores for value in key]
                rows = connection.execute(
                    f"SELECT path,chunk_no,source,text,vector_json,embedding_json,embedding_model,location FROM chunks WHERE {clauses}", parameters
                ).fetchall()
            elif dense_query:
                rows = connection.execute(
                    "SELECT path,chunk_no,source,text,vector_json,embedding_json,embedding_model,location FROM chunks"
                ).fetchall()
            else:
                rows = []
        scored = []
        query_terms = set(terms)
        normalized_query = re.sub(r"\s+", "", query.casefold())
        for row_index, (path, chunk_no, source, text, vector_json, embedding_json, embedding_model, location) in enumerate(rows):
            dense_stored = json.loads(embedding_json or "[]")
            if dense_query and embedding_model == self.embedding_model and dense_stored:
                vector_score = max(0.0, _dense_cosine(dense_query, dense_stored))
                vector_backend = "semantic"
            else:
                vector_score = max(0.0, _cosine(query_vector, json.loads(vector_json or "{}")))
                vector_backend = "offline-hash"
            lexical_score = fts_scores.get((path, chunk_no), 0.0)
            searchable = f"{source} {location} {text}"
            searchable_terms = set(_search_terms(searchable))
            matched_terms = query_terms & searchable_terms
            coverage = len(matched_terms) / max(1, min(len(query_terms), 24))
            compact_text = re.sub(r"\s+", "", text.casefold())
            phrase_bonus = 0.24 if normalized_query and normalized_query in compact_text else 0.0
            source_bonus = min(0.12, 0.03 * len(query_terms & set(_search_terms(source))))
            score = 0.30 * lexical_score + 0.32 * vector_score + 0.30 * coverage + phrase_bonus + source_bonus
            if phrase_bonus:
                match_tier = "exact_phrase"
            elif len(matched_terms) >= 2 and coverage >= 0.35:
                match_tier = "multi_term"
            elif matched_terms:
                match_tier = "partial"
            else:
                match_tier = "semantic"
            if score < max(0.0, float(min_score)):
                continue
            scored.append((score, -row_index, {
                "knowledge_id": _knowledge_id(path, chunk_no),
                "chunk_no": chunk_no,
                "source": source,
                "location": location,
                "text": text,
                "score": round(score, 4),
                "vector_backend": vector_backend,
                "match_tier": match_tier,
                "matched_terms": sorted(matched_terms)[:20],
                "query": query,
            }))
        scored.sort(reverse=True, key=lambda item: (item[0], item[1]))
        selected, total = [], 0
        for _, _, chunk in scored:
            if len(selected) >= max(1, top_k):
                break
            if selected and total + len(chunk["text"]) > max_chars:
                continue
            selected.append(chunk)
            total += len(chunk["text"])
        return selected

    def search_many(
        self,
        queries: list[str],
        top_k: int = 12,
        max_chars: int = 60000,
        *,
        min_score: float = 0.02,
        per_source_limit: int = 6,
    ) -> list[dict]:
        """Merge several staged queries with de-duplication and source diversity."""
        unique_queries = list(dict.fromkeys(str(item).strip() for item in queries if str(item).strip()))
        if not unique_queries:
            return []
        candidate_count = max(20, min(80, max(1, top_k) * 3))
        merged: dict[str, dict] = {}
        dense_queries = self._embed_many(unique_queries) if self.embedding_model else None
        for query_index, query in enumerate(unique_queries):
            for item in self.search(
                query,
                top_k=candidate_count,
                max_chars=max(max_chars * 2, 80_000),
                min_score=min_score,
                candidate_limit=max(120, candidate_count * 20),
                _dense_query_override=(dense_queries[query_index] if dense_queries else None),
            ):
                knowledge_id = item["knowledge_id"]
                previous = merged.get(knowledge_id)
                if previous is None:
                    merged[knowledge_id] = {**item, "matched_queries": [query]}
                    continue
                previous["matched_queries"] = list(dict.fromkeys([*previous.get("matched_queries", []), query]))
                if float(item.get("score") or 0) > float(previous.get("score") or 0):
                    preserved_queries = previous["matched_queries"]
                    merged[knowledge_id] = {**item, "matched_queries": preserved_queries}

        ranked = sorted(
            merged.values(),
            key=lambda item: (
                -float(item.get("score") or 0),
                -len(item.get("matched_queries", [])),
                str(item.get("source", "")),
                int(item.get("chunk_no") or 0),
            ),
        )
        selected: list[dict] = []
        source_counts: dict[str, int] = {}
        seen_text: set[str] = set()
        total = 0
        for item in ranked:
            source = str(item.get("source", ""))
            if source_counts.get(source, 0) >= max(1, per_source_limit):
                continue
            text_key = re.sub(r"\s+", "", str(item.get("text", ""))).casefold()[:1200]
            if text_key and text_key in seen_text:
                continue
            if selected and total + len(item["text"]) > max_chars:
                continue
            selected.append(item)
            source_counts[source] = source_counts.get(source, 0) + 1
            total += len(item["text"])
            if text_key:
                seen_text.add(text_key)
            if len(selected) >= max(1, top_k):
                break
        return selected
