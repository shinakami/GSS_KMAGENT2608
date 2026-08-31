"""Durable full-text web page and paragraph index used by web research."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import zlib
from datetime import datetime, timezone
from pathlib import Path

from .sqlite_utils import sqlite_connection


_LOCK = threading.RLock()


def default_web_index_path() -> Path:
    return Path(os.getenv("BDBU_WEB_INDEX_DATABASE", ".bdbu_data/web_evidence.sqlite3"))


class WebEvidenceIndex:
    """Content-addressed page snapshots plus a persistent SQLite FTS5 chunk index."""

    def __init__(self, database: Path | None = None):
        self.database = Path(database or default_web_index_path())
        self.database.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha256(str(text).encode("utf-8")).hexdigest()

    def _ensure_schema(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS web_pages(
                content_sha256 TEXT PRIMARY KEY, canonical_url TEXT NOT NULL,
                title TEXT NOT NULL, fetched_at TEXT NOT NULL,
                full_text_zlib BLOB NOT NULL, full_text_chars INTEGER NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )"""
        )
        connection.execute(
            """CREATE INDEX IF NOT EXISTS idx_web_pages_url
               ON web_pages(canonical_url,fetched_at)"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS web_chunks(
                content_sha256 TEXT NOT NULL, chunk_no INTEGER NOT NULL,
                chunk_text TEXT NOT NULL, token_text TEXT NOT NULL,
                PRIMARY KEY(content_sha256,chunk_no),
                FOREIGN KEY(content_sha256) REFERENCES web_pages(content_sha256)
            )"""
        )
        connection.execute(
            """CREATE VIRTUAL TABLE IF NOT EXISTS web_chunks_fts USING fts5(
                content_sha256 UNINDEXED, chunk_no UNINDEXED, token_text,
                tokenize='unicode61 remove_diacritics 2'
            )"""
        )

    def load_or_index(self, source: dict, chunks, token_text) -> list[dict]:
        """Return cached chunks when possible, otherwise persist the complete page once."""
        full_text = str(source.get("full_text") or "")
        if not full_text:
            return []
        digest = self.content_hash(full_text)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with _LOCK, sqlite_connection(self.database, timeout=30) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            self._ensure_schema(connection)
            rows = connection.execute(
                """SELECT chunk_no,chunk_text FROM web_chunks
                   WHERE content_sha256=? ORDER BY chunk_no""",
                (digest,),
            ).fetchall()
            cache_hit = bool(rows)
            if not rows:
                chunk_values = chunks() if callable(chunks) else chunks
                connection.execute(
                    """INSERT OR IGNORE INTO web_pages(
                        content_sha256,canonical_url,title,fetched_at,full_text_zlib,full_text_chars
                    ) VALUES(?,?,?,?,?,?)""",
                    (
                        digest, str(source.get("url") or ""), str(source.get("title") or ""), now,
                        sqlite3.Binary(zlib.compress(full_text.encode("utf-8"))), len(full_text),
                    ),
                )
                for chunk in chunk_values:
                    chunk_no = int(chunk["chunk_no"])
                    text = str(chunk["text"])
                    tokens = " ".join(token_text(f"{source.get('title', '')} {text}")) or "__empty__"
                    connection.execute(
                        """INSERT OR IGNORE INTO web_chunks(
                            content_sha256,chunk_no,chunk_text,token_text
                        ) VALUES(?,?,?,?)""",
                        (digest, chunk_no, text, tokens),
                    )
                    connection.execute(
                        """INSERT INTO web_chunks_fts(
                            content_sha256,chunk_no,token_text
                        ) SELECT ?,?,? WHERE NOT EXISTS(
                            SELECT 1 FROM web_chunks_fts
                            WHERE content_sha256=? AND chunk_no=?
                        )""",
                        (digest, chunk_no, tokens, digest, chunk_no),
                    )
                rows = [(int(item["chunk_no"]), str(item["text"])) for item in chunk_values]
        citation_id = source.get("citation_id")
        source_key = f"S{citation_id}" if isinstance(citation_id, int) else "WEB"
        return [
            {
                "chunk_id": f"{source_key}-C{int(chunk_no)}",
                "citation_id": citation_id,
                "url": source.get("url", ""),
                "title": source.get("title", ""),
                "source_rank": int(source.get("search_rank") or 0),
                "chunk_no": int(chunk_no),
                "text": str(text),
                "content_sha256": digest,
                "paragraph_index_cache_hit": cache_hit,
            }
            for chunk_no, text in rows
        ]

    def bm25_search(self, chunks: list[dict], queries: list[str], token_text, limit: int) -> list[dict]:
        if not chunks or limit <= 0:
            return []
        hashes = sorted({str(item.get("content_sha256") or "") for item in chunks if item.get("content_sha256")})
        if not hashes:
            return []
        by_key = {
            (str(item["content_sha256"]), int(item["chunk_no"])): dict(item)
            for item in chunks
        }
        hits: dict[tuple[str, int], dict] = {}
        placeholders = ",".join("?" for _ in hashes)
        with _LOCK, sqlite_connection(self.database, timeout=30) as connection:
            self._ensure_schema(connection)
            for query in queries:
                tokens = list(dict.fromkeys(token_text(query)))
                if not tokens:
                    continue
                expression = " OR ".join('"' + value.replace('"', '""') + '"' for value in tokens[:64])
                rows = connection.execute(
                    f"""SELECT content_sha256,chunk_no,bm25(web_chunks_fts) AS score
                        FROM web_chunks_fts
                        WHERE web_chunks_fts MATCH ? AND content_sha256 IN ({placeholders})
                        ORDER BY score LIMIT ?""",
                    (expression, *hashes, int(limit)),
                ).fetchall()
                for query_rank, (digest, chunk_no, raw_score) in enumerate(rows, 1):
                    key = (str(digest), int(chunk_no))
                    if key not in by_key:
                        continue
                    score = max(0.0, -float(raw_score or 0.0))
                    item = hits.setdefault(
                        key,
                        {**by_key[key], "bm25_score": score, "query_ranks": []},
                    )
                    item["bm25_score"] = max(float(item["bm25_score"]), score)
                    item["query_ranks"].append(query_rank)
        ranked = sorted(
            hits.values(),
            key=lambda item: (min(item["query_ranks"]), -float(item["bm25_score"]), item["chunk_id"]),
        )[:limit]
        for rank, item in enumerate(ranked, 1):
            item["bm25_rank"] = rank
        return ranked

    def stats(self) -> dict:
        if not self.database.is_file():
            return {"pages": 0, "chunks": 0, "database": str(self.database)}
        with _LOCK, sqlite_connection(self.database, timeout=10) as connection:
            self._ensure_schema(connection)
            pages = int(connection.execute("SELECT COUNT(*) FROM web_pages").fetchone()[0])
            chunks = int(connection.execute("SELECT COUNT(*) FROM web_chunks").fetchone()[0])
        return {"pages": pages, "chunks": chunks, "database": str(self.database)}
