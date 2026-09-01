"""Shared, cached and batched OpenAI-compatible embedding service."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from openai import OpenAI

from .chat_jobs import ChatJobCancelled
from .llm_client import (
    MODEL_PRIORITY_EMBEDDING_INDEX,
    MODEL_PRIORITY_EMBEDDING_QUERY,
    model_service_capacity,
    service_key_for_base_url,
)
from .sqlite_utils import sqlite_connection


class EmbeddingService:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        cache_database: Path,
        batch_size: int = 8,
        timeout: float = 120,
    ):
        self.model = str(model).strip()
        self.base_url = str(base_url).strip()
        self.api_key = api_key
        self.batch_size = max(1, min(128, int(batch_size)))
        self.timeout = timeout
        self.cache_database = Path(cache_database)
        self.cache_database.parent.mkdir(parents=True, exist_ok=True)
        self._client: OpenAI | None = None
        self._lock = threading.RLock()
        self._inflight_lock = threading.Lock()
        self._inflight: dict[tuple[str, str], threading.Event] = {}
        try:
            request_concurrency = int(os.getenv("LOCAL_EMBEDDING_MAX_CONCURRENCY", "2"))
        except ValueError:
            request_concurrency = 2
        self._request_slots = threading.BoundedSemaphore(max(1, min(16, request_concurrency)))
        llm_base_url = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
        self.shares_llm_capacity = bool(
            llm_base_url
            and service_key_for_base_url(self.base_url) == service_key_for_base_url(llm_base_url)
        )
        self.preprocessing_version = "embedding-input-v2"
        endpoint_fingerprint = hashlib.sha256(
            f"{self.base_url.rstrip('/').casefold()}\0{self.model}\0{self.preprocessing_version}".encode("utf-8")
        ).hexdigest()[:24]
        self.cache_namespace = f"{self.model}:{endpoint_fingerprint}"
        try:
            cache_max_entries = int(os.getenv("LOCAL_EMBEDDING_CACHE_MAX_ENTRIES", "10000"))
        except ValueError:
            cache_max_entries = 10_000
        self.cache_max_entries = max(100, cache_max_entries)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            # Keep the original table readable for older deployments, but do
            # not reuse it: its primary key omitted the endpoint/revision and
            # could silently mix incompatible vectors from different servers.
            connection.execute(
                """CREATE TABLE IF NOT EXISTS embedding_cache(
                    model TEXT NOT NULL, text_sha256 TEXT NOT NULL,
                    vector_json TEXT NOT NULL, dimensions INTEGER NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(model,text_sha256)
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS embedding_cache_v2(
                    namespace TEXT NOT NULL, model TEXT NOT NULL,
                    text_sha256 TEXT NOT NULL, vector_json TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, input_kind TEXT NOT NULL DEFAULT 'text',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    last_accessed TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(namespace,text_sha256,input_kind)
                )"""
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_embedding_cache_v2_access "
                "ON embedding_cache_v2(namespace,last_accessed)"
            )

    def _connect(self):
        return sqlite_connection(self.cache_database, timeout=20)

    @staticmethod
    def _identity(text: str) -> str:
        return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

    @staticmethod
    def _valid_vector(vector: object, dimensions: int | None = None) -> bool:
        return bool(
            isinstance(vector, list)
            and vector
            and (dimensions is None or len(vector) == dimensions)
            and all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in vector)
        )

    def _load_cached(self, texts: list[str], *, input_kind: str = "text") -> dict[int, list[float]]:
        identities = [self._identity(text) for text in texts]
        if not identities:
            return {}
        cached: dict[int, list[float]] = {}
        with self._lock, self._connect() as connection:
            for start in range(0, len(identities), 400):
                group = identities[start : start + 400]
                placeholders = ",".join("?" for _ in group)
                rows = connection.execute(
                    f"SELECT text_sha256,vector_json,dimensions FROM embedding_cache_v2 "
                    f"WHERE namespace=? AND input_kind=? AND text_sha256 IN ({placeholders})",
                    (self.cache_namespace, input_kind, *group),
                ).fetchall()
                by_hash = {row[0]: (json.loads(row[1]), int(row[2])) for row in rows}
                for offset, identity in enumerate(group, start):
                    value = by_hash.get(identity)
                    vector, dimensions = value if value else (None, 0)
                    if self._valid_vector(vector, dimensions):
                        cached[offset] = [float(value) for value in vector]
                if rows:
                    connection.executemany(
                        "UPDATE embedding_cache_v2 SET last_accessed=CURRENT_TIMESTAMP "
                        "WHERE namespace=? AND input_kind=? AND text_sha256=?",
                        [(self.cache_namespace, input_kind, row[0]) for row in rows],
                    )
        return cached

    def _save_cached(self, items: list[tuple[str, list[float]]], *, input_kind: str = "text") -> None:
        if not items:
            return
        with self._lock, self._connect() as connection:
            connection.executemany(
                """INSERT INTO embedding_cache_v2(
                       namespace,model,text_sha256,vector_json,dimensions,input_kind
                   ) VALUES(?,?,?,?,?,?)
                   ON CONFLICT(namespace,text_sha256,input_kind) DO UPDATE SET
                       vector_json=excluded.vector_json,dimensions=excluded.dimensions,
                       updated_at=CURRENT_TIMESTAMP,last_accessed=CURRENT_TIMESTAMP""",
                [
                    (
                        self.cache_namespace,
                        self.model,
                        self._identity(text),
                        json.dumps(vector, separators=(",", ":")),
                        len(vector),
                        input_kind,
                    )
                    for text, vector in items
                ],
            )
            overflow = int(connection.execute(
                "SELECT MAX(0,COUNT(*)-?) FROM embedding_cache_v2 WHERE namespace=?",
                (self.cache_max_entries, self.cache_namespace),
            ).fetchone()[0])
            if overflow:
                connection.execute(
                    "DELETE FROM embedding_cache_v2 WHERE rowid IN ("
                    "SELECT rowid FROM embedding_cache_v2 WHERE namespace=? "
                    "ORDER BY last_accessed ASC,updated_at ASC LIMIT ?)",
                    (self.cache_namespace, overflow),
                )

    @staticmethod
    def _cancelled(cancelled) -> bool:
        return bool(cancelled and cancelled())

    def _wait_for_event(self, event: threading.Event, cancelled) -> None:
        while not event.wait(0.1):
            if self._cancelled(cancelled):
                raise InterruptedError("embedding request cancelled")

    def _acquire_request_slot(self, cancelled) -> None:
        while not self._request_slots.acquire(timeout=0.1):
            if self._cancelled(cancelled):
                raise InterruptedError("embedding request cancelled")

    def _model_capacity(self, *, input_kind: str, cancelled):
        if not self.shares_llm_capacity:
            return nullcontext()
        priority = (
            MODEL_PRIORITY_EMBEDDING_QUERY
            if input_kind == "query"
            else MODEL_PRIORITY_EMBEDDING_INDEX
        )
        return model_service_capacity(
            self.base_url,
            priority=priority,
            cancelled=cancelled,
            workload="embedding",
        )

    def _claim_missing(
        self,
        identities: list[str],
        *,
        input_kind: str,
    ) -> tuple[list[str], dict[str, threading.Event]]:
        claimed: list[str] = []
        waiting: dict[str, threading.Event] = {}
        with self._inflight_lock:
            for identity in identities:
                key = (input_kind, identity)
                event = self._inflight.get(key)
                if event is None:
                    event = threading.Event()
                    self._inflight[key] = event
                    claimed.append(identity)
                else:
                    waiting[identity] = event
        return claimed, waiting

    def _release_claims(self, identities: list[str], *, input_kind: str) -> None:
        with self._inflight_lock:
            for identity in identities:
                event = self._inflight.pop((input_kind, identity), None)
                if event is not None:
                    event.set()

    def embed_many(
        self,
        texts: list[str],
        *,
        client_override: Any = None,
        force_refresh: bool = False,
        input_kind: str = "text",
        cancelled=None,
    ) -> tuple[list[list[float]], dict]:
        values = [str(text) for text in texts]
        if not values:
            return [], {"requested": 0, "cache_hits": 0, "api_inputs": 0, "batches": 0}
        identities = [self._identity(value) for value in values]
        text_by_identity = dict(zip(identities, values))
        cached = {} if force_refresh else self._load_cached(values, input_kind=input_kind)
        resolved: dict[str, list[float]] = {
            identities[index]: vector for index, vector in cached.items()
        }
        initial_cache_hits = sum(identity in resolved for identity in identities)
        pending = list(dict.fromkeys(identity for identity in identities if identity not in resolved))
        batches = 0
        api_inputs = 0
        while pending:
            if self._cancelled(cancelled):
                raise InterruptedError("embedding request cancelled")
            claimed, waiting = self._claim_missing(pending, input_kind=input_kind)
            outstanding_claims = list(claimed)
            try:
                # A different process may have populated the durable cache
                # between the initial read and this process claiming the key.
                if claimed and not force_refresh:
                    claim_texts = [text_by_identity[identity] for identity in claimed]
                    claim_cache = self._load_cached(claim_texts, input_kind=input_kind)
                    already_cached = []
                    for index, vector in claim_cache.items():
                        identity = claimed[index]
                        resolved[identity] = vector
                        already_cached.append(identity)
                    if already_cached:
                        self._release_claims(already_cached, input_kind=input_kind)
                        outstanding_claims = [item for item in outstanding_claims if item not in set(already_cached)]

                if outstanding_claims:
                    client = client_override
                    if client is None:
                        with self._lock:
                            if self._client is None:
                                self._client = OpenAI(
                                    base_url=self.base_url or None,
                                    api_key=self.api_key or "local-no-key",
                                    timeout=self.timeout,
                                    max_retries=0,
                                )
                            client = self._client
                    while outstanding_claims:
                        if self._cancelled(cancelled):
                            raise InterruptedError("embedding request cancelled")
                        batch_ids = outstanding_claims[: self.batch_size]
                        batch_texts = [text_by_identity[identity] for identity in batch_ids]
                        try:
                            # Durable endpoint capacity is always acquired before
                            # the process-local semaphore. This single lock order
                            # prevents an embedding/LLM ABBA deadlock.
                            with self._model_capacity(input_kind=input_kind, cancelled=cancelled):
                                # Another process can fill the SQLite cache while
                                # this request waits in the durable endpoint
                                # queue. Recheck after acquiring the lease so a
                                # queued duplicate never consumes a model call.
                                if not force_refresh:
                                    queued_cache = self._load_cached(
                                        batch_texts, input_kind=input_kind
                                    )
                                    cached_batch_ids: list[str] = []
                                    for index, vector in queued_cache.items():
                                        identity = batch_ids[index]
                                        resolved[identity] = vector
                                        cached_batch_ids.append(identity)
                                    if cached_batch_ids:
                                        self._release_claims(
                                            cached_batch_ids, input_kind=input_kind
                                        )
                                        cached_batch_set = set(cached_batch_ids)
                                        outstanding_claims = [
                                            item for item in outstanding_claims
                                            if item not in cached_batch_set
                                        ]
                                        batch_ids = [
                                            item for item in batch_ids
                                            if item not in cached_batch_set
                                        ]
                                        batch_texts = [
                                            text_by_identity[identity]
                                            for identity in batch_ids
                                        ]
                                if not batch_ids:
                                    continue
                                self._acquire_request_slot(cancelled)
                                try:
                                    response = client.embeddings.create(model=self.model, input=batch_texts)
                                finally:
                                    self._request_slots.release()
                        except ChatJobCancelled as exc:
                            raise InterruptedError("embedding request cancelled") from exc
                        response_items: dict[int, Any] = {}
                        for fallback_index, item in enumerate(response.data):
                            response_index = int(getattr(item, "index", fallback_index))
                            if response_index in response_items or not 0 <= response_index < len(batch_ids):
                                raise ValueError("embedding endpoint returned invalid vector indexes")
                            response_items[response_index] = item
                        if set(response_items) != set(range(len(batch_ids))):
                            raise ValueError("embedding endpoint returned an unexpected vector count")
                        new_items: list[tuple[str, list[float]]] = []
                        for response_index, identity in enumerate(batch_ids):
                            vector = [float(value) for value in response_items[response_index].embedding]
                            if not self._valid_vector(vector):
                                raise ValueError("embedding endpoint returned an invalid vector")
                            resolved[identity] = vector
                            new_items.append((text_by_identity[identity], vector))
                        self._save_cached(new_items, input_kind=input_kind)
                        self._release_claims(batch_ids, input_kind=input_kind)
                        released = set(batch_ids)
                        outstanding_claims = [item for item in outstanding_claims if item not in released]
                        api_inputs += len(batch_ids)
                        batches += 1
            finally:
                # Never strand waiters when a producer is cancelled or the
                # endpoint rejects one batch.
                if outstanding_claims:
                    self._release_claims(outstanding_claims, input_kind=input_kind)

            for identity, event in waiting.items():
                self._wait_for_event(event, cancelled)
                cached_value = self._load_cached(
                    [text_by_identity[identity]], input_kind=input_kind
                ).get(0)
                if cached_value is not None:
                    resolved[identity] = cached_value
            pending = [identity for identity in pending if identity not in resolved]

        result = [resolved[identity] for identity in identities]
        if len(result) != len(values) or len({len(vector) for vector in result}) != 1:
            raise ValueError("embedding vectors have inconsistent dimensions")
        return result, {
            "requested": len(values),
            "cache_hits": len(values) - api_inputs,
            "initial_cache_hits": initial_cache_hits,
            "api_inputs": api_inputs,
            "batches": batches,
            "dimensions": len(result[0]) if result else 0,
            "namespace": self.cache_namespace,
            "shared_model_capacity": self.shares_llm_capacity,
        }

    def cache_status(self) -> dict:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*),COALESCE(MAX(dimensions),0) FROM embedding_cache_v2 WHERE namespace=?",
                (self.cache_namespace,),
            ).fetchone()
        return {
            "model": self.model,
            "namespace": self.cache_namespace,
            "cached_vectors": int(row[0]),
            "dimensions": int(row[1]),
            "max_entries": self.cache_max_entries,
        }


_SERVICES: dict[tuple[str, str, str, str], EmbeddingService] = {}
_SERVICES_LOCK = threading.Lock()


def shared_embedding_service(
    *,
    model: str,
    base_url: str,
    api_key: str,
    cache_database: Path,
    batch_size: int = 8,
) -> EmbeddingService:
    key = (
        str(model), str(base_url), str(Path(cache_database).resolve()),
        hashlib.sha256(str(api_key).encode("utf-8")).hexdigest()[:12],
    )
    with _SERVICES_LOCK:
        service = _SERVICES.get(key)
        if service is None:
            service = EmbeddingService(
                model=model,
                base_url=base_url,
                api_key=api_key,
                cache_database=cache_database,
                batch_size=batch_size,
            )
            _SERVICES[key] = service
        return service
