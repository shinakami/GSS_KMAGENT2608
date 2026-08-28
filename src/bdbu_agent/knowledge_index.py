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
import time
import uuid
from html import unescape
from pathlib import Path

from .chat_jobs import ChatJobCancelled
from .document_loader import _terms, extract_text_from_bytes, make_chunks
from .embedding_service import shared_embedding_service
from .sqlite_utils import sqlite_connection


VECTOR_DIMENSIONS = 384
INDEX_FORMAT_VERSION = 5
DEFAULT_EMBEDDING_MAX_CHARS = 1200
DEFAULT_EMBEDDING_BATCH_SIZE = 8
EMBEDDING_REBUILD_SUCCESS_STATUSES = frozenset({
    "rebuilt", "partial", "skipped", "up_to_date"
})


def embedding_rebuild_succeeded(result: dict | None) -> bool:
    """Return whether embedding maintenance completed without data loss."""
    return str((result or {}).get("status") or "") in EMBEDDING_REBUILD_SUCCESS_STATUSES


def is_legacy_embedding_up_to_date_error(error: object) -> bool:
    """Recognize the harmless failure persisted by builds before this fix."""
    return (
        unescape(str(error or "")).strip().casefold()
        == "semantic index is already up to date"
    )


_MAINTENANCE_LOCKS: dict[str, threading.RLock] = {}
_MAINTENANCE_LOCKS_GUARD = threading.Lock()


def _maintenance_lock_for(database: Path) -> threading.RLock:
    key = str(Path(database).resolve()).casefold()
    with _MAINTENANCE_LOCKS_GUARD:
        lock = _MAINTENANCE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _MAINTENANCE_LOCKS[key] = lock
        return lock
_shared_indexes: dict[tuple[str, str, str], "KnowledgeIndex"] = {}
_shared_indexes_lock = threading.Lock()


def _bounded_int(value: str | None, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value or default)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _llamaindex_mode(value: str | None) -> str:
    mode = str(value if value is not None else os.getenv("LOCAL_LLAMA_INDEX_MODE", "off")).strip().lower()
    return mode if mode in {"off", "shadow", "hybrid"} else "off"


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
    """Create lexical terms while retaining term frequency.

    Chinese single characters made almost every long document look related and
    converting the tokens to a set removed BM25's term-frequency signal.  Keep
    Latin terms and Chinese bigrams in document order; callers that need a set
    can still create one explicitly.
    """
    value = str(text or "").casefold()
    terms = re.findall(r"[a-z0-9_.+/-]{2,}", value)
    for run in re.findall(r"[\u4e00-\u9fff]+", value):
        if len(run) == 1:
            continue
        terms.extend(run[index:index + 2] for index in range(len(run) - 1))
    return [term for term in terms if term.strip()]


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
    """Return the legacy ID used only when migrating an older index."""
    digest = hashlib.sha256(f"{Path(path).resolve()}\0{chunk_no}".encode("utf-8")).hexdigest()
    return "K" + digest[:12].upper()


def _permanent_knowledge_id(
    source_uuid: str,
    content_sha256: str,
    location: str,
    occurrence: int,
) -> str:
    """Identify one immutable chunk revision independently of its file path."""
    digest = hashlib.sha256(
        f"{source_uuid}\0{content_sha256}\0{location}\0{occurrence}".encode("utf-8")
    ).hexdigest()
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
        llamaindex_mode: str | None = None,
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
        # Persist endpoint + model + preprocessing identity, not only the model
        # label. Reusing vectors after an endpoint/deployment change can silently
        # mix incompatible embedding spaces.
        self.embedding_identity = (
            self._embedding_service.cache_namespace if self._embedding_service is not None else ""
        )
        self.embedding_last_audit: dict = {}
        self.embedding_error = ""
        # LlamaIndex augments only multi-query knowledge retrieval.  It is
        # lazy-loaded so normal chat and application startup pay no import cost.
        self.llamaindex_mode = _llamaindex_mode(llamaindex_mode)
        self._llamaindex_adapter = None
        self.retrieval_last_audit: dict = {}
        self.retrieval_error = ""
        self._vector_cache_signature = ""
        self._vector_rows_cache: list[tuple] = []
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Refresh and embedding rebuild are maintenance operations over the
        # same active rows. Share this lock across KnowledgeIndex instances in
        # the process; content-hash CAS below remains the cross-process guard.
        self._maintenance_lock = _maintenance_lock_for(self.database)
        with self._maintenance_lock, self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS files(
                    path TEXT PRIMARY KEY, source TEXT NOT NULL, size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL,
                    index_version INTEGER NOT NULL DEFAULT 0,
                    verified_at REAL NOT NULL DEFAULT 0
                )"""
            )
            file_columns = {row[1] for row in connection.execute("PRAGMA table_info(files)")}
            if "index_version" not in file_columns:
                connection.execute("ALTER TABLE files ADD COLUMN index_version INTEGER NOT NULL DEFAULT 0")
            if "source_uuid" not in file_columns:
                connection.execute("ALTER TABLE files ADD COLUMN source_uuid TEXT NOT NULL DEFAULT ''")
            if "verified_at" not in file_columns:
                connection.execute("ALTER TABLE files ADD COLUMN verified_at REAL NOT NULL DEFAULT 0")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS index_meta(
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                )"""
            )
            connection.execute(
                "INSERT OR IGNORE INTO index_meta(key,value) VALUES('vector_generation',0)"
            )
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
            if "source_uuid" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN source_uuid TEXT NOT NULL DEFAULT ''")
            if "content_sha256" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN content_sha256 TEXT NOT NULL DEFAULT ''")
            if "knowledge_id" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN knowledge_id TEXT NOT NULL DEFAULT ''")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_knowledge_id "
                "ON chunks(knowledge_id) WHERE knowledge_id<>''"
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunk_revisions(
                    knowledge_id TEXT PRIMARY KEY,
                    source_uuid TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    source TEXT NOT NULL,
                    path TEXT NOT NULL,
                    chunk_no INTEGER NOT NULL,
                    location TEXT NOT NULL DEFAULT '',
                    text TEXT NOT NULL,
                    vector_json TEXT NOT NULL DEFAULT '{}',
                    embedding_json TEXT NOT NULL DEFAULT '[]',
                    embedding_model TEXT NOT NULL DEFAULT '',
                    first_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    active INTEGER NOT NULL DEFAULT 1
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_revisions_active "
                "ON chunk_revisions(active,source_uuid)"
            )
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
                (self.embedding_identity,),
            ).fetchone()[0] if self.embedding_model else 0
            sample = connection.execute(
                """SELECT embedding_json FROM chunks
                   WHERE embedding_model=? AND embedding_json<>'[]' LIMIT 1""",
                (self.embedding_identity,),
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
            "llamaindex": self.llamaindex_status(),
        }

    def llamaindex_status(self) -> dict:
        """Return hybrid retrieval mode and the last privacy-safe audit."""
        adapter = self._llamaindex_adapter
        return {
            "mode": self.llamaindex_mode,
            "backend": "LlamaIndex BM25 + native RRF" if self.llamaindex_mode != "off" else "native only",
            "status": (
                "disabled"
                if self.llamaindex_mode == "off"
                else "fallback" if self.retrieval_error else "ready"
            ),
            "error": self.retrieval_error,
            "last_audit": dict(self.retrieval_last_audit),
            "index_cached": bool(adapter is not None and getattr(adapter, "_signature", "")),
        }

    def set_llamaindex_mode(self, mode: str) -> str:
        """Change retrieval mode at runtime; persisted UI settings own the choice."""
        self.llamaindex_mode = _llamaindex_mode(mode)
        return self.llamaindex_mode

    def _get_llamaindex_adapter(self):
        if self._llamaindex_adapter is None:
            from .llamaindex_retrieval import LlamaIndexRetrievalAdapter

            self._llamaindex_adapter = LlamaIndexRetrievalAdapter(
                self.database,
                tokenizer=_search_terms,
            )
        return self._llamaindex_adapter

    def rebuild_embeddings(self, *, cancelled=None, force_refresh: bool = False) -> dict:
        """Rebuild vectors with revision CAS, reusing durable content-hash cache by default."""
        with self._maintenance_lock:
            if not self.embedding_model:
                return {**self.embedding_status(), "status": "skipped", "message": "LOCAL_EMBEDDING_MODEL 未設定"}
            with self._lock, self._connect() as connection:
                if force_refresh:
                    rows = connection.execute(
                        """SELECT path,chunk_no,text,content_sha256,knowledge_id
                           FROM chunks ORDER BY path,chunk_no"""
                    ).fetchall()
                else:
                    rows = connection.execute(
                        """SELECT path,chunk_no,text,content_sha256,knowledge_id
                           FROM chunks
                           WHERE embedding_model<>? OR embedding_json='[]'
                           ORDER BY path,chunk_no""",
                        (self.embedding_identity,),
                    ).fetchall()
            if not rows:
                return {
                    **self.embedding_status(),
                    "status": "up_to_date",
                    "updated_revisions": 0,
                    "message": "semantic index is already up to date",
                }
            if cancelled and cancelled():
                raise ChatJobCancelled()
            vectors = self._embed_many(
                [row[2] for row in rows],
                force_refresh=force_refresh,
                cancelled=cancelled,
            )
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
            updated = skipped = 0
            with self._lock, self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                for row_index, (
                    (path, chunk_no, _text, content_sha256, knowledge_id), payload
                ) in enumerate(zip(rows, payloads)):
                    if row_index % 128 == 0 and cancelled and cancelled():
                        raise ChatJobCancelled()
                    cursor = connection.execute(
                        """UPDATE chunks SET embedding_json=?,embedding_model=?
                           WHERE path=? AND chunk_no=? AND content_sha256=? AND knowledge_id=?""",
                        (
                            payload, self.embedding_identity, path, chunk_no,
                            content_sha256, knowledge_id,
                        ),
                    )
                    if cursor.rowcount != 1:
                        skipped += 1
                        continue
                    updated += 1
                    connection.execute(
                        """UPDATE chunk_revisions
                           SET embedding_json=?,embedding_model=?,last_seen=CURRENT_TIMESTAMP
                           WHERE knowledge_id=? AND content_sha256=?""",
                        (payload, self.embedding_identity, knowledge_id, content_sha256),
                    )
                if updated:
                    self._bump_vector_generation(connection)
                connection.commit()
            self._invalidate_vector_cache()
            status = "partial" if skipped else "rebuilt"
            return {
                **self.embedding_status(),
                "status": status,
                "updated_revisions": updated,
                "skipped_changed_revisions": skipped,
                "message": (
                    f"semantic index rebuilt; skipped {skipped} changed revisions"
                    if skipped else "semantic index rebuilt"
                ),
            }

    def _embed_many(
        self,
        texts: list[str],
        *,
        force_refresh: bool = False,
        input_kind: str = "passage",
        cancelled=None,
    ) -> list[list[float]] | None:
        if not self.embedding_model or not texts:
            return None
        try:
            segments: list[tuple[int, str]] = []
            for text_index, source_text in enumerate(texts):
                if cancelled and cancelled():
                    raise ChatJobCancelled()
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
                input_kind=input_kind,
                cancelled=cancelled,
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
        except InterruptedError as exc:
            from .chat_jobs import ChatJobCancelled

            raise ChatJobCancelled() from exc
        except Exception as exc:  # Endpoint support is optional; lexical retrieval must remain usable.
            if cancelled and cancelled():
                from .chat_jobs import ChatJobCancelled

                raise ChatJobCancelled() from exc
            self.embedding_error = str(exc)
            return None

    def _connect(self):
        return sqlite_connection(self.database, timeout=20)

    @staticmethod
    def _bump_vector_generation(connection: sqlite3.Connection) -> None:
        connection.execute(
            "UPDATE index_meta SET value=value+1 WHERE key='vector_generation'"
        )

    @staticmethod
    def _vector_generation(connection: sqlite3.Connection) -> int:
        row = connection.execute(
            "SELECT value FROM index_meta WHERE key='vector_generation'"
        ).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _repair_indexes(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT path,chunk_no,source,text,vector_json,location,source_uuid,content_sha256,knowledge_id "
            "FROM chunks"
        ).fetchall()
        file_uuids = {
            path: source_uuid
            for path, source_uuid in connection.execute("SELECT path,source_uuid FROM files")
        }
        for path, source_uuid in list(file_uuids.items()):
            if source_uuid:
                continue
            source_uuid = uuid.uuid4().hex
            file_uuids[path] = source_uuid
            connection.execute("UPDATE files SET source_uuid=? WHERE path=?", (source_uuid, path))
        fts_count = connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        needs_fts = fts_count != len(rows)
        if needs_fts:
            connection.execute("DELETE FROM chunks_fts")
        for path, chunk_no, source, text, vector_json, location, source_uuid, content_sha256, knowledge_id in rows:
            source_uuid = source_uuid or file_uuids.get(path) or uuid.uuid4().hex
            content_sha256 = content_sha256 or hashlib.sha256(str(text).encode("utf-8")).hexdigest()
            # Preserve legacy public IDs during migration. Future content
            # revisions receive content-addressed IDs during refresh.
            knowledge_id = knowledge_id or _knowledge_id(path, int(chunk_no))
            connection.execute(
                "UPDATE chunks SET source_uuid=?,content_sha256=?,knowledge_id=? "
                "WHERE path=? AND chunk_no=?",
                (source_uuid, content_sha256, knowledge_id, path, chunk_no),
            )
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
        # Active chunks are only the retrieval view. Preserve every public K
        # revision separately so old conversations remain resolvable after a
        # document is edited or removed.
        connection.execute("UPDATE chunk_revisions SET active=0")
        for (path,) in connection.execute("SELECT DISTINCT path FROM chunks"):
            KnowledgeIndex._sync_path_revisions(connection, path, active=True)

    @staticmethod
    def _sync_path_revisions(
        connection: sqlite3.Connection,
        path: str,
        *,
        active: bool,
    ) -> None:
        rows = connection.execute(
            """SELECT knowledge_id,source_uuid,content_sha256,source,path,chunk_no,
                      location,text,vector_json,embedding_json,embedding_model
               FROM chunks WHERE path=? ORDER BY chunk_no""",
            (path,),
        ).fetchall()
        for row in rows:
            knowledge_id, source_uuid, content_sha256 = str(row[0]), str(row[1]), str(row[2])
            existing = connection.execute(
                "SELECT source_uuid,content_sha256,text FROM chunk_revisions WHERE knowledge_id=?",
                (knowledge_id,),
            ).fetchone()
            if existing and (
                str(existing[0]) != source_uuid
                or str(existing[1]) != content_sha256
                or str(existing[2]) != str(row[7])
            ):
                raise sqlite3.IntegrityError(
                    f"knowledge ID collision detected for {knowledge_id}"
                )
            connection.execute(
                """INSERT INTO chunk_revisions(
                       knowledge_id,source_uuid,content_sha256,source,path,chunk_no,
                       location,text,vector_json,embedding_json,embedding_model,active
                   ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(knowledge_id) DO UPDATE SET
                       source=excluded.source,path=excluded.path,chunk_no=excluded.chunk_no,
                       vector_json=excluded.vector_json,
                       embedding_json=excluded.embedding_json,
                       embedding_model=excluded.embedding_model,
                       last_seen=CURRENT_TIMESTAMP,active=excluded.active""",
                (*row, 1 if active else 0),
            )

    def resolve_knowledge_id(self, knowledge_id: str) -> dict | None:
        """Resolve an active or historical immutable K revision."""
        normalized = str(knowledge_id or "").strip().upper()
        if not re.fullmatch(r"K[0-9A-F]{12}", normalized):
            return None
        with self._lock, self._connect() as connection:
            row = connection.execute(
                """SELECT knowledge_id,source_uuid,content_sha256,source,path,chunk_no,
                          location,text,embedding_model,active,first_seen,last_seen
                   FROM chunk_revisions WHERE knowledge_id=?""",
                (normalized,),
            ).fetchone()
        if row is None:
            return None
        return {
            "knowledge_id": row[0],
            "source_uuid": row[1],
            "content_sha256": row[2],
            "source": row[3],
            "path": row[4],
            "chunk_no": int(row[5]),
            "location": row[6],
            "text": row[7],
            "embedding_model": row[8],
            "active": bool(row[9]),
            "first_seen": row[10],
            "last_seen": row[11],
        }

    def _invalidate_vector_cache(self) -> None:
        self._vector_cache_signature = ""
        self._vector_rows_cache = []

    def _load_vector_rows(self, *, cancelled=None) -> list[tuple]:
        """Load and decode the immutable vector corpus once per index revision."""
        with self._lock, self._connect() as connection:
            files = connection.execute(
                "SELECT path,sha256,index_version FROM files ORDER BY path"
            ).fetchall()
            generation = self._vector_generation(connection)
            signature = hashlib.sha256(
                json.dumps(
                    [files, self.embedding_identity, generation],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            if signature == self._vector_cache_signature:
                return self._vector_rows_cache
            raw_rows = connection.execute(
                "SELECT path,chunk_no,source,text,vector_json,embedding_json,embedding_model,location,"
                "knowledge_id,content_sha256,source_uuid FROM chunks ORDER BY path,chunk_no"
            ).fetchall()
        rows = []
        for row_index, row in enumerate(raw_rows):
            if row_index % 128 == 0 and cancelled and cancelled():
                raise ChatJobCancelled()
            rows.append((
                *row[:4],
                json.loads(row[4] or "{}"),
                json.loads(row[5] or "[]"),
                *row[6:],
            ))
        self._vector_cache_signature = signature
        self._vector_rows_cache = rows
        return rows

    def refresh(self, folder: Path, *, cancelled=None) -> dict:
        with self._maintenance_lock:
            return self._refresh_locked(folder, cancelled=cancelled)

    def _refresh_locked(self, folder: Path, *, cancelled=None) -> dict:
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        current = {str(path.resolve()): path for path in folder.iterdir() if path.is_file()}
        changed = 0
        removed = 0
        errors: list[dict] = []
        hash_audit_seconds = _bounded_int(
            os.getenv("LOCAL_KNOWLEDGE_HASH_AUDIT_SECONDS"), 3600, 60, 604_800
        )
        with self._lock, self._connect() as connection:
            stored = {
                row[0]: {
                    "source": row[1], "size": row[2], "mtime_ns": row[3],
                    "sha256": row[4], "index_version": row[5], "source_uuid": row[6],
                    "verified_at": float(row[7] or 0),
                    "needs_embedding": bool(row[8]) if self.embedding_model else False,
                }
                for row in connection.execute(
                    """SELECT f.path,f.source,f.size,f.mtime_ns,f.sha256,
                              f.index_version,f.source_uuid,f.verified_at,
                              EXISTS(
                                  SELECT 1 FROM chunks c WHERE c.path=f.path
                                  AND (c.embedding_model<>? OR c.embedding_json='[]')
                              )
                       FROM files f""",
                    (self.embedding_identity,),
                )
            }
        missing_paths = set(stored) - set(current)
        claimed_renames: set[str] = set()

        for path_key, path in current.items():
            if cancelled and cancelled():
                from .chat_jobs import ChatJobCancelled

                raise ChatJobCancelled()
            previous = stored.get(path_key)
            try:
                initial_stat = path.stat()
                if (
                    previous
                    and previous["index_version"] == INDEX_FORMAT_VERSION
                    and int(previous["size"]) == int(initial_stat.st_size)
                    and int(previous["mtime_ns"]) == int(initial_stat.st_mtime_ns)
                    and not previous["needs_embedding"]
                    and time.time() - float(previous["verified_at"]) < hash_audit_seconds
                ):
                    # Size/mtime are the cheap incremental generation signal;
                    # a bounded periodic full hash audit still detects exotic
                    # same-size/same-mtime replacements.
                    continue
                # Hash and extract the exact same byte snapshot. Retry once if
                # the directory entry changes while it is being read.
                data = b""
                stable_stat = None
                for _attempt in range(2):
                    before = path.stat()
                    data = path.read_bytes()
                    after = path.stat()
                    if (
                        before.st_size == after.st_size == len(data)
                        and before.st_mtime_ns == after.st_mtime_ns
                    ):
                        stable_stat = after
                        break
                if stable_stat is None:
                    raise OSError("檔案在索引讀取期間持續變更")
                digest = hashlib.sha256(data).hexdigest()
            except OSError as exc:
                errors.append({"source": path.name, "stage": "read", "error": str(exc)})
                continue
            if cancelled and cancelled():
                raise ChatJobCancelled()

            rename_from = ""
            if previous is None:
                rename_from = next(
                    (
                        candidate for candidate in sorted(missing_paths - claimed_renames)
                        if stored[candidate]["sha256"] == digest
                    ),
                    "",
                )
                if rename_from:
                    previous = stored[rename_from]
                    claimed_renames.add(rename_from)
            force_reembed = bool(
                previous
                and previous["index_version"] == INDEX_FORMAT_VERSION
                and previous["sha256"] == digest
                and previous.get("needs_embedding")
                and self.embedding_model
            )
            if (
                previous
                and previous["index_version"] == INDEX_FORMAT_VERSION
                and previous["sha256"] == digest
                and not force_reembed
            ):
                with self._lock, self._connect() as connection:
                    if rename_from:
                        connection.execute("BEGIN IMMEDIATE")
                        connection.execute(
                            "UPDATE chunks SET path=?,source=? WHERE path=?",
                            (path_key, path.name, rename_from),
                        )
                        connection.execute(
                            "UPDATE chunks_fts SET path=?,source=? WHERE path=?",
                            (path_key, path.name, rename_from),
                        )
                        connection.execute(
                            """UPDATE files SET path=?,source=?,size=?,mtime_ns=?,verified_at=?
                               WHERE path=?""",
                            (
                                path_key, path.name, stable_stat.st_size,
                                stable_stat.st_mtime_ns, time.time(), rename_from,
                            ),
                        )
                        self._sync_path_revisions(connection, path_key, active=True)
                        self._bump_vector_generation(connection)
                        connection.commit()
                        changed += 1
                    else:
                        connection.execute(
                            "UPDATE files SET size=?,mtime_ns=?,verified_at=? WHERE path=?",
                            (stable_stat.st_size, stable_stat.st_mtime_ns, time.time(), path_key),
                        )
                continue
            try:
                chunks = make_chunks(extract_text_from_bytes(path.name, data), path.name)
                if not chunks:
                    raise ValueError("文件沒有可索引文字")
            except Exception as exc:
                errors.append({"source": path.name, "stage": "extract", "error": str(exc)})
                continue
            if cancelled and cancelled():
                raise ChatJobCancelled()
            dense_vectors = self._embed_many(
                [chunk["text"] for chunk in chunks],
                cancelled=cancelled,
            )
            embedding_failed = bool(self.embedding_model and dense_vectors is None)
            if embedding_failed:
                errors.append({
                    "source": path.name,
                    "stage": "embedding",
                    "error": self.embedding_error or "embedding service returned no vectors",
                })
                # When only the semantic vector was missing for an unchanged
                # revision, keep the existing active rows intact. New/modified
                # documents still receive a lexical index and explicit partial
                # status so they do not disappear completely.
                if force_reembed:
                    with self._lock, self._connect() as connection:
                        if rename_from:
                            connection.execute("BEGIN IMMEDIATE")
                            connection.execute(
                                "UPDATE chunks SET path=?,source=? WHERE path=?",
                                (path_key, path.name, rename_from),
                            )
                            connection.execute(
                                "UPDATE chunks_fts SET path=?,source=? WHERE path=?",
                                (path_key, path.name, rename_from),
                            )
                            connection.execute(
                                """UPDATE files SET path=?,source=?,size=?,mtime_ns=?,verified_at=?
                                   WHERE path=?""",
                                (
                                    path_key, path.name, stable_stat.st_size,
                                    stable_stat.st_mtime_ns, time.time(), rename_from,
                                ),
                            )
                            self._sync_path_revisions(connection, path_key, active=True)
                            self._bump_vector_generation(connection)
                            connection.commit()
                            changed += 1
                        else:
                            connection.execute(
                                "UPDATE files SET size=?,mtime_ns=?,verified_at=? WHERE path=?",
                                (stable_stat.st_size, stable_stat.st_mtime_ns, time.time(), path_key),
                            )
                    continue
            source_uuid = str((previous or {}).get("source_uuid") or uuid.uuid4().hex)
            old_path = rename_from or path_key
            with self._lock, self._connect() as connection:
                old_rows = connection.execute(
                    "SELECT content_sha256,location,knowledge_id FROM chunks WHERE path=?",
                    (old_path,),
                ).fetchall()
            reusable_ids: dict[tuple[str, str], list[str]] = {}
            for old_content_hash, old_location, old_knowledge_id in old_rows:
                reusable_ids.setdefault((str(old_content_hash), str(old_location or "")), []).append(
                    str(old_knowledge_id)
                )
            occurrences: dict[tuple[str, str], int] = {}
            prepared_rows = []
            for index, chunk in enumerate(chunks):
                terms = _search_terms(chunk["text"])
                dense = dense_vectors[index] if dense_vectors else []
                location = _chunk_location(chunk["text"])
                content_sha256 = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
                identity_key = (content_sha256, location)
                occurrence = occurrences.get(identity_key, 0)
                occurrences[identity_key] = occurrence + 1
                reusable = reusable_ids.get(identity_key, [])
                knowledge_id = (
                    reusable.pop(0)
                    if reusable
                    else _permanent_knowledge_id(source_uuid, content_sha256, location, occurrence)
                )
                prepared_rows.append({
                    "index": index,
                    "text": chunk["text"],
                    "terms": terms,
                    "vector_json": json.dumps(_vectorize(chunk["text"]), separators=(",", ":")),
                    "embedding_json": json.dumps(dense, separators=(",", ":")),
                    "embedding_model": self.embedding_identity if dense else "",
                    "location": location,
                    "content_sha256": content_sha256,
                    "knowledge_id": knowledge_id,
                })

            with self._lock, self._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                if rename_from:
                    self._sync_path_revisions(connection, rename_from, active=False)
                    connection.execute("DELETE FROM chunks_fts WHERE path=?", (rename_from,))
                    connection.execute("DELETE FROM chunks WHERE path=?", (rename_from,))
                    connection.execute("DELETE FROM files WHERE path=?", (rename_from,))
                self._sync_path_revisions(connection, path_key, active=False)
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (path_key,))
                connection.execute("DELETE FROM chunks WHERE path=?", (path_key,))
                for row in prepared_rows:
                    connection.execute(
                        """INSERT INTO chunks(path,chunk_no,source,text,terms_json,vector_json,
                           embedding_json,embedding_model,location,source_uuid,content_sha256,knowledge_id)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            path_key, row["index"], path.name, row["text"],
                            json.dumps(row["terms"], ensure_ascii=False), row["vector_json"],
                            row["embedding_json"], row["embedding_model"], row["location"],
                            source_uuid, row["content_sha256"], row["knowledge_id"],
                        ),
                    )
                    connection.execute(
                        "INSERT INTO chunks_fts(path,chunk_no,source,text,search_terms) VALUES(?,?,?,?,?)",
                        (path_key, row["index"], path.name, row["text"], " ".join(row["terms"])),
                    )
                connection.execute(
                    """INSERT INTO files(
                           path,source,size,mtime_ns,sha256,index_version,source_uuid,verified_at
                       ) VALUES(?,?,?,?,?,?,?,?)
                       ON CONFLICT(path) DO UPDATE SET source=excluded.source,size=excluded.size,
                       mtime_ns=excluded.mtime_ns,sha256=excluded.sha256,
                       index_version=excluded.index_version,source_uuid=excluded.source_uuid,
                       verified_at=excluded.verified_at""",
                    (
                        path_key, path.name, stable_stat.st_size, stable_stat.st_mtime_ns, digest,
                        INDEX_FORMAT_VERSION, source_uuid, time.time(),
                    ),
                )
                self._sync_path_revisions(connection, path_key, active=True)
                self._bump_vector_generation(connection)
                connection.commit()
            changed += 1

        with self._lock, self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            for missing_index, missing in enumerate(sorted(missing_paths - claimed_renames)):
                if missing_index % 128 == 0 and cancelled and cancelled():
                    raise ChatJobCancelled()
                self._sync_path_revisions(connection, missing, active=False)
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (missing,))
                connection.execute("DELETE FROM chunks WHERE path=?", (missing,))
                connection.execute("DELETE FROM files WHERE path=?", (missing,))
                removed += 1
            if removed:
                self._bump_vector_generation(connection)
            connection.commit()
        if changed or removed:
            self._invalidate_vector_cache()

        with self._lock, self._connect() as connection:
            file_count = connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        retrieval_prewarm = {}
        if self.llamaindex_mode != "off" and (changed or removed or self._llamaindex_adapter is not None):
            try:
                retrieval_prewarm = self._get_llamaindex_adapter().prewarm()
                self.retrieval_error = ""
            except Exception as exc:
                # Indexing remains usable even if the optional BM25 path fails.
                self.retrieval_error = str(exc)
                retrieval_prewarm = {"status": "fallback", "error": self.retrieval_error}
        return {
            "status": "partial" if errors else "ready",
            "changed": changed,
            "removed": removed,
            "files": file_count,
            "chunks": chunk_count,
            "errors": errors,
            "retrieval": retrieval_prewarm,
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
        cancelled=None,
    ) -> list[dict]:
        if cancelled and cancelled():
            raise ChatJobCancelled()
        terms = _search_terms(query)
        if not terms:
            return []
        query_vector = _vectorize(query)
        if _dense_query_override is not None:
            dense_query = list(_dense_query_override)
        else:
            dense_query_result = self._embed_many(
                [query], input_kind="query", cancelled=cancelled
            )
            dense_query = dense_query_result[0] if dense_query_result else []
        if cancelled and cancelled():
            raise ChatJobCancelled()
        candidate_limit = candidate_limit or max(100, max(1, top_k) * 20)
        unique_terms = list(dict.fromkeys(terms))
        match_query = " OR ".join('"' + term.replace('"', '""') + '"' for term in unique_terms[:80])
        with self._lock, self._connect() as connection:
            try:
                fts_rows = connection.execute(
                    """SELECT path,chunk_no,bm25(chunks_fts) AS rank
                       FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?""",
                    (match_query, candidate_limit),
                ).fetchall()
            except sqlite3.OperationalError:
                fts_rows = []
            # FTS5 bm25() is lower-is-better (usually negative). Convert the
            # already ordered result list to a monotonic reciprocal rank rather
            # than reversing it through abs(rank).
            fts_scores = {
                (path, chunk_no): 1.0 / float(position)
                for position, (path, chunk_no, _rank) in enumerate(fts_rows, 1)
            }
        corpus_rows = self._load_vector_rows(cancelled=cancelled)
        rows = (
            corpus_rows
            if dense_query
            else [row for row in corpus_rows if (row[0], row[1]) in fts_scores]
        )
        scored = []
        query_terms = set(unique_terms)
        normalized_query = re.sub(r"\s+", "", query.casefold())
        for row_index, (
            path, chunk_no, source, text, vector_stored, dense_stored, embedding_model,
            location, knowledge_id, content_sha256, source_uuid,
        ) in enumerate(rows):
            if row_index % 128 == 0 and cancelled and cancelled():
                raise ChatJobCancelled()
            if dense_query and embedding_model == self.embedding_identity and dense_stored:
                vector_score = max(0.0, _dense_cosine(dense_query, dense_stored))
                vector_backend = "semantic"
            else:
                vector_score = max(0.0, _cosine(query_vector, vector_stored))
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
                "knowledge_id": knowledge_id or _knowledge_id(path, chunk_no),
                "chunk_no": chunk_no,
                "source": source,
                "source_uuid": source_uuid,
                "content_sha256": content_sha256,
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
            if total + len(chunk["text"]) > max_chars:
                continue
            selected.append(chunk)
            total += len(chunk["text"])
        return selected

    def _search_many_native(
        self,
        queries: list[str],
        top_k: int = 12,
        max_chars: int = 60000,
        *,
        min_score: float = 0.02,
        per_source_limit: int = 6,
        _dense_query_override: list[float] | None = None,
        cancelled=None,
    ) -> list[dict]:
        """Run the established FTS5 + vector multi-query implementation."""
        unique_queries = list(dict.fromkeys(str(item).strip() for item in queries if str(item).strip()))
        if not unique_queries:
            return []
        candidate_count = max(20, min(80, max(1, top_k) * 3))
        merged: dict[str, dict] = {}
        # Synonym/field expansion is useful for lexical retrieval but embedding
        # every variant multiplies endpoint calls without adding independent
        # semantic intent. Embed one canonical chapter query and batch lexical
        # variants locally.
        canonical_query = " ".join(unique_queries)[:1200]
        if _dense_query_override is not None:
            dense_query = list(_dense_query_override)
        else:
            dense_result = (
                self._embed_many(
                    [canonical_query], input_kind="query", cancelled=cancelled
                )
                if self.embedding_model else None
            )
            dense_query = dense_result[0] if dense_result else []
        for query in unique_queries:
            if cancelled and cancelled():
                raise ChatJobCancelled()
            for item in self.search(
                query,
                top_k=candidate_count,
                max_chars=max(max_chars * 2, 80_000),
                min_score=min_score,
                candidate_limit=max(120, candidate_count * 20),
                _dense_query_override=[],
                cancelled=cancelled,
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

        if dense_query:
            for item in self.search(
                canonical_query,
                top_k=candidate_count,
                max_chars=max(max_chars * 2, 80_000),
                min_score=min_score,
                candidate_limit=max(120, candidate_count * 20),
                _dense_query_override=dense_query,
                cancelled=cancelled,
            ):
                knowledge_id = item["knowledge_id"]
                previous = merged.get(knowledge_id)
                if previous is None:
                    merged[knowledge_id] = {**item, "matched_queries": ["semantic:canonical"]}
                else:
                    previous["matched_queries"] = list(dict.fromkeys([
                        *previous.get("matched_queries", []), "semantic:canonical",
                    ]))
                    if float(item.get("score") or 0) > float(previous.get("score") or 0):
                        queries_for_item = previous["matched_queries"]
                        merged[knowledge_id] = {**item, "matched_queries": queries_for_item}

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
        for ranked_index, item in enumerate(ranked):
            if ranked_index % 128 == 0 and cancelled and cancelled():
                raise ChatJobCancelled()
            source = str(item.get("source", ""))
            if source_counts.get(source, 0) >= max(1, per_source_limit):
                continue
            text_key = re.sub(r"\s+", "", str(item.get("text", ""))).casefold()[:1200]
            if text_key and text_key in seen_text:
                continue
            if total + len(item["text"]) > max_chars:
                continue
            selected.append(item)
            source_counts[source] = source_counts.get(source, 0) + 1
            total += len(item["text"])
            if text_key:
                seen_text.add(text_key)
            if len(selected) >= max(1, top_k):
                break
        return selected

    @staticmethod
    def _limit_results(
        ranked: list[dict], *, top_k: int, max_chars: int, per_source_limit: int,
    ) -> list[dict]:
        selected: list[dict] = []
        source_counts: dict[str, int] = {}
        total = 0
        for item in ranked:
            source = str(item.get("source", ""))
            if source_counts.get(source, 0) >= max(1, per_source_limit):
                continue
            length = len(str(item.get("text", "")))
            if total + length > max_chars:
                continue
            selected.append(item)
            source_counts[source] = source_counts.get(source, 0) + 1
            total += length
            if len(selected) >= max(1, top_k):
                break
        return selected

    def search_many_batch(
        self,
        requests: list[dict],
        *,
        retrieval_mode: str | None = None,
        cancelled=None,
    ) -> list[list[dict]]:
        """Batch semantic query preparation for several chapter searches.

        Each chapter still receives independent lexical/fusion limits, but all
        canonical query vectors are sent to EmbeddingService together.  This is
        the API used by document-level retrieval planners to avoid one HTTP
        embedding request per chapter.
        """
        normalized: list[dict] = []
        canonicals: list[str] = []
        for request_index, request in enumerate(requests):
            if request_index % 128 == 0 and cancelled and cancelled():
                raise ChatJobCancelled()
            item = dict(request or {})
            queries = list(dict.fromkeys(
                str(value).strip() for value in item.get("queries", [])
                if str(value).strip()
            ))
            item["queries"] = queries
            if retrieval_mode is not None:
                item["retrieval_mode"] = retrieval_mode
            normalized.append(item)
            canonicals.append(" ".join(queries)[:1200])
        if not normalized:
            return []
        if cancelled and cancelled():
            raise ChatJobCancelled()
        dense_vectors: list[list[float]] = [[] for _item in normalized]
        active_canonicals = [
            (index, canonical)
            for index, canonical in enumerate(canonicals)
            if canonical
        ]
        if self.embedding_model and active_canonicals:
            embedded = self._embed_many(
                [canonical for _index, canonical in active_canonicals],
                input_kind="query",
                cancelled=cancelled,
            )
            if embedded is not None:
                if len(embedded) != len(active_canonicals):
                    raise ValueError("批次查詢向量數量與章節請求不一致")
                for (index, _canonical), vector in zip(active_canonicals, embedded):
                    dense_vectors[index] = vector
        results: list[list[dict]] = []
        for index, item in enumerate(normalized):
            if cancelled and cancelled():
                raise ChatJobCancelled()
            results.append(self.search_many(
                item["queries"],
                top_k=int(item.get("top_k", 12)),
                max_chars=int(item.get("max_chars", 60_000)),
                min_score=float(item.get("min_score", 0.02)),
                per_source_limit=int(item.get("per_source_limit", 6)),
                retrieval_mode=item.get("retrieval_mode"),
                _dense_query_override=dense_vectors[index],
                cancelled=cancelled,
            ))
        return results

    def search_many(
        self,
        queries: list[str],
        top_k: int = 12,
        max_chars: int = 60000,
        *,
        min_score: float = 0.02,
        per_source_limit: int = 6,
        retrieval_mode: str | None = None,
        _dense_query_override: list[float] | None = None,
        cancelled=None,
    ) -> list[dict]:
        """Retrieve knowledge with a safe off/shadow/hybrid LlamaIndex path."""
        # A running job owns an immutable retrieval choice.  UI reruns may
        # update ``self.llamaindex_mode`` for later jobs, but must not alter an
        # already queued request.
        mode = self.llamaindex_mode if retrieval_mode is None else _llamaindex_mode(retrieval_mode)
        started = time.perf_counter()
        fusion_candidates = max(40, min(100, max(1, top_k) * 5))
        native_pool = self._search_many_native(
            queries,
            top_k=top_k if mode == "off" else fusion_candidates,
            max_chars=max_chars if mode == "off" else max(max_chars * 3, 160_000),
            min_score=min_score,
            per_source_limit=(
                per_source_limit
                if mode == "off"
                else max(per_source_limit, fusion_candidates)
            ),
            _dense_query_override=_dense_query_override,
            cancelled=cancelled,
        )
        native = self._limit_results(
            native_pool, top_k=top_k, max_chars=max_chars, per_source_limit=per_source_limit
        )
        native_ms = round((time.perf_counter() - started) * 1000, 2)
        if mode == "off":
            self.retrieval_last_audit = {
                "mode": "off",
                "status": "native",
                "native_ms": native_ms,
                "native_count": len(native),
            }
            return native
        unique_queries = list(dict.fromkeys(str(item).strip() for item in queries if str(item).strip()))
        if not unique_queries:
            return native
        try:
            if cancelled and cancelled():
                raise ChatJobCancelled()
            adapter = self._get_llamaindex_adapter()
            hybrid, audit = adapter.fuse(
                unique_queries,
                native_pool,
                top_k=top_k,
                max_chars=max_chars,
                per_source_limit=per_source_limit,
            )
            self.retrieval_error = str(audit.get("error", ""))
            self.retrieval_last_audit = {
                "mode": mode,
                "native_ms": native_ms,
                **audit,
            }
            if cancelled and cancelled():
                raise ChatJobCancelled()
            if mode == "shadow":
                adapter.append_shadow_audit(self.retrieval_last_audit)
                return native
            # Keep resource constraints at the public boundary even when an
            # optional adapter returns its own fallback result.
            return self._limit_results(
                hybrid,
                top_k=top_k,
                max_chars=max_chars,
                per_source_limit=per_source_limit,
            )
        except ChatJobCancelled:
            raise
        except Exception as exc:  # Hybrid retrieval can never break knowledge production.
            self.retrieval_error = str(exc)
            self.retrieval_last_audit = {
                "mode": mode,
                "status": "fallback",
                "native_ms": native_ms,
                "native_count": len(native),
                "error": self.retrieval_error,
            }
            return native


def shared_knowledge_index(database: Path) -> KnowledgeIndex:
    """Reuse one warm index per database and embedding configuration.

    Agent tool calls previously rebuilt schema state and discarded decoded
    vector/BM25 caches on every round.  The key includes the semantic endpoint
    identity so changing deployment configuration cannot reuse an incompatible
    in-memory service.
    """
    resolved = Path(database).resolve()
    model = os.getenv("LOCAL_EMBEDDING_MODEL", "").strip()
    endpoint = _normalize_openai_base_url(
        os.getenv("LOCAL_EMBEDDING_BASE_URL") or os.getenv("LOCAL_LLM_BASE_URL", "")
    )
    key = (str(resolved), model, endpoint)
    with _shared_indexes_lock:
        index = _shared_indexes.get(key)
        if index is None:
            index = KnowledgeIndex(resolved)
            _shared_indexes[key] = index
        return index
