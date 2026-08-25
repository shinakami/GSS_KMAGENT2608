"""Shared, cached and batched OpenAI-compatible embedding service."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from openai import OpenAI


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
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS embedding_cache(
                    model TEXT NOT NULL, text_sha256 TEXT NOT NULL,
                    vector_json TEXT NOT NULL, dimensions INTEGER NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(model,text_sha256)
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.cache_database, timeout=20)

    @staticmethod
    def _identity(text: str) -> str:
        return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

    def _load_cached(self, texts: list[str]) -> dict[int, list[float]]:
        identities = [self._identity(text) for text in texts]
        if not identities:
            return {}
        cached: dict[int, list[float]] = {}
        with self._lock, self._connect() as connection:
            for start in range(0, len(identities), 400):
                group = identities[start : start + 400]
                placeholders = ",".join("?" for _ in group)
                rows = connection.execute(
                    f"SELECT text_sha256,vector_json FROM embedding_cache "
                    f"WHERE model=? AND text_sha256 IN ({placeholders})",
                    (self.model, *group),
                ).fetchall()
                by_hash = {row[0]: json.loads(row[1]) for row in rows}
                for offset, identity in enumerate(group, start):
                    vector = by_hash.get(identity)
                    if isinstance(vector, list) and vector:
                        cached[offset] = [float(value) for value in vector]
        return cached

    def _save_cached(self, items: list[tuple[str, list[float]]]) -> None:
        if not items:
            return
        with self._lock, self._connect() as connection:
            connection.executemany(
                """INSERT INTO embedding_cache(model,text_sha256,vector_json,dimensions)
                   VALUES(?,?,?,?)
                   ON CONFLICT(model,text_sha256) DO UPDATE SET
                       vector_json=excluded.vector_json,dimensions=excluded.dimensions,
                       updated_at=CURRENT_TIMESTAMP""",
                [
                    (
                        self.model,
                        self._identity(text),
                        json.dumps(vector, separators=(",", ":")),
                        len(vector),
                    )
                    for text, vector in items
                ],
            )

    def embed_many(
        self,
        texts: list[str],
        *,
        client_override: Any = None,
        force_refresh: bool = False,
    ) -> tuple[list[list[float]], dict]:
        values = [str(text) for text in texts]
        if not values:
            return [], {"requested": 0, "cache_hits": 0, "api_inputs": 0, "batches": 0}
        cached = {} if force_refresh else self._load_cached(values)
        missing = [(index, text) for index, text in enumerate(values) if index not in cached]
        vectors: list[list[float] | None] = [cached.get(index) for index in range(len(values))]
        batches = 0
        if missing:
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
            for start in range(0, len(missing), self.batch_size):
                batch = missing[start : start + self.batch_size]
                response = client.embeddings.create(model=self.model, input=[text for _index, text in batch])
                ordered = sorted(response.data, key=lambda item: getattr(item, "index", 0))
                if len(ordered) != len(batch):
                    raise ValueError("embedding endpoint returned an unexpected vector count")
                new_items = []
                for (index, text), item in zip(batch, ordered):
                    vector = [float(value) for value in item.embedding]
                    if not vector:
                        raise ValueError("embedding endpoint returned an empty vector")
                    vectors[index] = vector
                    new_items.append((text, vector))
                self._save_cached(new_items)
                batches += 1
        result = [vector for vector in vectors if vector is not None]
        if len(result) != len(values) or len({len(vector) for vector in result}) != 1:
            raise ValueError("embedding vectors have inconsistent dimensions")
        return result, {
            "requested": len(values),
            "cache_hits": len(cached),
            "api_inputs": len(missing),
            "batches": batches,
            "dimensions": len(result[0]) if result else 0,
        }

    def cache_status(self) -> dict:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*),COALESCE(MAX(dimensions),0) FROM embedding_cache WHERE model=?",
                (self.model,),
            ).fetchone()
        return {"model": self.model, "cached_vectors": int(row[0]), "dimensions": int(row[1])}


_SERVICES: dict[tuple[str, str, str], EmbeddingService] = {}
_SERVICES_LOCK = threading.Lock()


def shared_embedding_service(
    *,
    model: str,
    base_url: str,
    api_key: str,
    cache_database: Path,
    batch_size: int = 8,
) -> EmbeddingService:
    key = (str(model), str(base_url), str(Path(cache_database).resolve()))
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
