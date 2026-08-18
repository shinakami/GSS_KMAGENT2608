"""Incremental FTS5 + deterministic vector knowledge index."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from pathlib import Path

from .document_loader import _terms, extract_text, make_chunks


VECTOR_DIMENSIONS = 384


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


def _knowledge_id(path: str, chunk_no: int) -> str:
    """Return a stable, human-citable ID for one indexed knowledge chunk."""
    digest = hashlib.sha256(f"{Path(path).resolve()}\0{chunk_no}".encode("utf-8")).hexdigest()
    return "K" + digest[:12].upper()


class KnowledgeIndex:
    def __init__(self, database: Path):
        self.database = Path(database)
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS files(
                    path TEXT PRIMARY KEY, source TEXT NOT NULL, size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL
                )"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS chunks(
                    path TEXT NOT NULL, chunk_no INTEGER NOT NULL, source TEXT NOT NULL,
                    text TEXT NOT NULL, terms_json TEXT NOT NULL,
                    vector_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY(path, chunk_no)
                )"""
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(chunks)")}
            if "vector_json" not in columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN vector_json TEXT NOT NULL DEFAULT '{}'")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)")
            connection.execute(
                """CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    path UNINDEXED, chunk_no UNINDEXED, source UNINDEXED, text, search_terms,
                    tokenize='unicode61'
                )"""
            )
            self._repair_indexes(connection)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=20)

    @staticmethod
    def _repair_indexes(connection: sqlite3.Connection) -> None:
        rows = connection.execute(
            "SELECT path,chunk_no,source,text,vector_json FROM chunks"
        ).fetchall()
        fts_count = connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        needs_fts = fts_count != len(rows)
        if needs_fts:
            connection.execute("DELETE FROM chunks_fts")
        for path, chunk_no, source, text, vector_json in rows:
            if not vector_json or vector_json == "{}":
                connection.execute(
                    "UPDATE chunks SET vector_json=? WHERE path=? AND chunk_no=?",
                    (json.dumps(_vectorize(text), separators=(",", ":")), path, chunk_no),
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
        with self._lock, self._connect() as connection:
            stored = {
                row[0]: {"size": row[1], "mtime_ns": row[2], "sha256": row[3]}
                for row in connection.execute("SELECT path,size,mtime_ns,sha256 FROM files")
            }
            for missing in set(stored) - set(current):
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (missing,))
                connection.execute("DELETE FROM chunks WHERE path=?", (missing,))
                connection.execute("DELETE FROM files WHERE path=?", (missing,))
                removed += 1
            for path_key, path in current.items():
                stat = path.stat()
                previous = stored.get(path_key)
                if previous and previous["size"] == stat.st_size and previous["mtime_ns"] == stat.st_mtime_ns:
                    continue
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if previous and previous["sha256"] == digest:
                    connection.execute(
                        "UPDATE files SET size=?,mtime_ns=? WHERE path=?",
                        (stat.st_size, stat.st_mtime_ns, path_key),
                    )
                    continue
                chunks = make_chunks(extract_text(path), path.name)
                connection.execute("DELETE FROM chunks_fts WHERE path=?", (path_key,))
                connection.execute("DELETE FROM chunks WHERE path=?", (path_key,))
                for index, chunk in enumerate(chunks):
                    terms = _search_terms(chunk["text"])
                    vector_json = json.dumps(_vectorize(chunk["text"]), separators=(",", ":"))
                    connection.execute(
                        "INSERT INTO chunks(path,chunk_no,source,text,terms_json,vector_json) VALUES(?,?,?,?,?,?)",
                        (path_key, index, path.name, chunk["text"], json.dumps(terms, ensure_ascii=False), vector_json),
                    )
                    connection.execute(
                        "INSERT INTO chunks_fts(path,chunk_no,source,text,search_terms) VALUES(?,?,?,?,?)",
                        (path_key, index, path.name, chunk["text"], " ".join(terms)),
                    )
                connection.execute(
                    """INSERT INTO files(path,source,size,mtime_ns,sha256) VALUES(?,?,?,?,?)
                       ON CONFLICT(path) DO UPDATE SET source=excluded.source,size=excluded.size,
                       mtime_ns=excluded.mtime_ns,sha256=excluded.sha256""",
                    (path_key, path.name, stat.st_size, stat.st_mtime_ns, digest),
                )
                changed += 1
            file_count = connection.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunk_count = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"changed": changed, "removed": removed, "files": file_count, "chunks": chunk_count}

    def search(self, query: str, top_k: int = 12, max_chars: int = 60000) -> list[dict]:
        terms = _search_terms(query)
        if not terms:
            return []
        query_vector = _vectorize(query)
        candidate_limit = max(100, max(1, top_k) * 20)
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
            if fts_scores:
                clauses = " OR ".join("(path=? AND chunk_no=?)" for _ in fts_scores)
                parameters = [value for key in fts_scores for value in key]
                rows = connection.execute(
                    f"SELECT path,chunk_no,source,text,vector_json FROM chunks WHERE {clauses}", parameters
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT path,chunk_no,source,text,vector_json FROM chunks"
                ).fetchall()
        scored = []
        for row_index, (path, chunk_no, source, text, vector_json) in enumerate(rows):
            vector_score = max(0.0, _cosine(query_vector, json.loads(vector_json or "{}")))
            lexical_score = fts_scores.get((path, chunk_no), 0.0)
            phrase_bonus = 0.15 if query.casefold() in text.casefold() else 0.0
            score = 0.55 * lexical_score + 0.45 * vector_score + phrase_bonus
            scored.append((score, -row_index, {
                "knowledge_id": _knowledge_id(path, chunk_no),
                "chunk_no": chunk_no,
                "source": source,
                "text": text,
                "score": round(score, 4),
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
