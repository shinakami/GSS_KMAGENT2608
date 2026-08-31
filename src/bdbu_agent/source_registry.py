"""Permanent, versioned per-conversation web citation registry."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import zlib
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from .sqlite_utils import sqlite_connection
from .web_search import canonical_url


_lock = threading.RLock()
_CITATION_RE = re.compile(r"\bS(\d+)\b", re.IGNORECASE)


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.execute(
        """CREATE TABLE IF NOT EXISTS source_registry(
            conversation_key TEXT NOT NULL, canonical_url TEXT NOT NULL,
            citation_id INTEGER NOT NULL, title TEXT NOT NULL,
            first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
            PRIMARY KEY(conversation_key,canonical_url),
            UNIQUE(conversation_key,citation_id)
        )"""
    )
    # Keep legacy columns so existing databases can migrate in place.
    connection.execute(
        """CREATE TABLE IF NOT EXISTS source_versions(
            conversation_key TEXT NOT NULL, citation_id INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL, fetched_at TEXT NOT NULL,
            title TEXT NOT NULL, excerpt TEXT NOT NULL,
            fetch_status TEXT NOT NULL DEFAULT '', content_chars INTEGER NOT NULL DEFAULT 0,
            version_no INTEGER NOT NULL DEFAULT 0,
            first_fetched_at TEXT NOT NULL DEFAULT '', last_seen_at TEXT NOT NULL DEFAULT '',
            snapshot_zlib BLOB NOT NULL DEFAULT X'', snapshot_codec TEXT NOT NULL DEFAULT 'zlib-utf8',
            snapshot_chars INTEGER NOT NULL DEFAULT 0,
            snapshot_complete INTEGER NOT NULL DEFAULT 0,
            origin_content_chars INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY(conversation_key,citation_id,content_sha256)
        )"""
    )
    columns = {row[1] for row in connection.execute("PRAGMA table_info(source_versions)")}
    additions = {
        "version_no": "INTEGER NOT NULL DEFAULT 0",
        "first_fetched_at": "TEXT NOT NULL DEFAULT ''",
        "last_seen_at": "TEXT NOT NULL DEFAULT ''",
        "snapshot_zlib": "BLOB NOT NULL DEFAULT X''",
        "snapshot_codec": "TEXT NOT NULL DEFAULT 'zlib-utf8'",
        "snapshot_chars": "INTEGER NOT NULL DEFAULT 0",
        "snapshot_complete": "INTEGER NOT NULL DEFAULT 0",
        "origin_content_chars": "INTEGER NOT NULL DEFAULT 0",
    }
    for name, definition in additions.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE source_versions ADD COLUMN {name} {definition}")

    next_versions: dict[tuple[str, int], int] = {}
    rows = connection.execute(
        """SELECT rowid,conversation_key,citation_id,version_no,fetched_at,excerpt,
                  content_chars,snapshot_zlib,first_fetched_at,last_seen_at
           FROM source_versions ORDER BY conversation_key,citation_id,rowid"""
    ).fetchall()
    for (
        rowid, conversation_key, citation_id, version_no, fetched_at,
        excerpt, content_chars, snapshot, first_fetched_at, last_seen_at,
    ) in rows:
        key = (str(conversation_key), int(citation_id))
        next_version = next_versions.get(key, 0) + 1
        next_versions[key] = max(next_version, int(version_no or 0))
        updates: dict[str, object] = {}
        if int(version_no or 0) <= 0:
            updates["version_no"] = next_version
        if not snapshot:
            text = str(excerpt or "")
            updates.update({
                "snapshot_zlib": sqlite3.Binary(zlib.compress(text.encode("utf-8"))),
                "snapshot_chars": len(text),
                "snapshot_complete": 0,
                "origin_content_chars": int(content_chars or len(text)),
            })
        if not first_fetched_at:
            updates["first_fetched_at"] = str(fetched_at or "")
        if not last_seen_at:
            updates["last_seen_at"] = str(fetched_at or "")
        if updates:
            assignments = ",".join(f"{name}=?" for name in updates)
            connection.execute(
                f"UPDATE source_versions SET {assignments} WHERE rowid=?",
                (*updates.values(), rowid),
            )
    connection.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_source_versions_number
           ON source_versions(conversation_key,citation_id,version_no)"""
    )
    connection.execute(
        """CREATE TABLE IF NOT EXISTS source_evidence_chunks(
            conversation_key TEXT NOT NULL, citation_id INTEGER NOT NULL,
            version_no INTEGER NOT NULL, chunk_no INTEGER NOT NULL,
            chunk_id TEXT NOT NULL, chunk_sha256 TEXT NOT NULL,
            chunk_text TEXT NOT NULL, fusion_score REAL NOT NULL DEFAULT 0,
            bm25_score REAL NOT NULL DEFAULT 0, semantic_score REAL NOT NULL DEFAULT 0,
            selected_at TEXT NOT NULL,
            PRIMARY KEY(conversation_key,citation_id,version_no,chunk_no)
        )"""
    )


def _valid_public_url(value: str) -> str:
    url = canonical_url(value)
    parsed = urlsplit(url)
    return url if parsed.scheme in {"http", "https"} and bool(parsed.netloc) else ""


def register_sources(database: Path, conversation_key: str, sources: list[dict]) -> list[dict]:
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    with _lock, sqlite_connection(database, timeout=20) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        # Serialize citation/version allocation across Streamlit processes.
        connection.execute("BEGIN IMMEDIATE")
        _ensure_schema(connection)
        next_id = int(connection.execute(
            "SELECT COALESCE(MAX(citation_id),0)+1 FROM source_registry WHERE conversation_key=?",
            (conversation_key,),
        ).fetchone()[0])
        registered = []
        for source in sources:
            item = dict(source)
            url = _valid_public_url(str(item.get("url", "")))
            if not url:
                item["citation_id"] = None
                item["citation_error"] = "invalid_source_url"
                registered.append(item)
                continue
            row = connection.execute(
                "SELECT citation_id FROM source_registry WHERE conversation_key=? AND canonical_url=?",
                (conversation_key, url),
            ).fetchone()
            if row:
                citation_id = int(row[0])
                connection.execute(
                    "UPDATE source_registry SET title=?,last_seen=? WHERE conversation_key=? AND canonical_url=?",
                    (str(item.get("title") or url), now, conversation_key, url),
                )
            else:
                citation_id = next_id
                next_id += 1
                connection.execute(
                    """INSERT INTO source_registry(
                        conversation_key,canonical_url,citation_id,title,first_seen,last_seen
                    ) VALUES(?,?,?,?,?,?)""",
                    (conversation_key, url, citation_id, str(item.get("title") or url), now, now),
                )

            evidence = str(item.get("full_text") or item.get("snippet") or "").strip()
            if evidence:
                content_sha256 = hashlib.sha256(evidence.encode("utf-8")).hexdigest()
                existing = connection.execute(
                    """SELECT version_no,snapshot_complete,snapshot_chars,origin_content_chars
                       FROM source_versions
                       WHERE conversation_key=? AND citation_id=? AND content_sha256=?""",
                    (conversation_key, citation_id, content_sha256),
                ).fetchone()
                if existing:
                    version = int(existing[0])
                    snapshot_complete = bool(existing[1])
                    snapshot_chars = int(existing[2] or len(evidence))
                    origin_chars = int(existing[3] or len(evidence))
                    # Content-addressed versions are immutable. Re-fetching the
                    # same bytes updates only last_seen_at.
                    connection.execute(
                        """UPDATE source_versions SET last_seen_at=?
                           WHERE conversation_key=? AND citation_id=? AND content_sha256=?""",
                        (now, conversation_key, citation_id, content_sha256),
                    )
                else:
                    version = int(connection.execute(
                        """SELECT COALESCE(MAX(version_no),0)+1 FROM source_versions
                           WHERE conversation_key=? AND citation_id=?""",
                        (conversation_key, citation_id),
                    ).fetchone()[0])
                    origin_chars = int(item.get("content_chars") or len(evidence))
                    complete = bool(item.get("full_text")) and len(evidence) >= origin_chars
                    snapshot_complete = bool(complete)
                    snapshot_chars = len(evidence)
                    connection.execute(
                        """INSERT INTO source_versions(
                            conversation_key,citation_id,content_sha256,fetched_at,title,excerpt,
                            fetch_status,content_chars,version_no,first_fetched_at,last_seen_at,
                            snapshot_zlib,snapshot_codec,snapshot_chars,snapshot_complete,
                            origin_content_chars
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            conversation_key, citation_id, content_sha256, now,
                            str(item.get("title") or url), evidence[:1000],
                            str(item.get("fetch_status") or ""), origin_chars,
                            version, now, now,
                            sqlite3.Binary(zlib.compress(evidence.encode("utf-8"))),
                            "zlib-utf8", len(evidence), int(complete), origin_chars,
                        ),
                    )
                item["content_sha256"] = content_sha256
                item["source_version"] = version
                item["source_snapshot_complete"] = snapshot_complete
                item["source_snapshot_chars"] = snapshot_chars
                item["source_origin_chars"] = origin_chars
                evidence_chunks = []
                for chunk in item.get("evidence_chunks") or []:
                    evidence_chunk = dict(chunk)
                    chunk_no = int(evidence_chunk.get("chunk_no") or 0)
                    chunk_text = str(evidence_chunk.get("text") or "")
                    if chunk_no <= 0 or not chunk_text:
                        continue
                    chunk_id = f"S{citation_id}-C{chunk_no}"
                    evidence_chunk.update({"citation_id": citation_id, "chunk_id": chunk_id})
                    evidence_chunks.append(evidence_chunk)
                    connection.execute(
                        """INSERT OR REPLACE INTO source_evidence_chunks(
                            conversation_key,citation_id,version_no,chunk_no,chunk_id,
                            chunk_sha256,chunk_text,fusion_score,bm25_score,semantic_score,selected_at
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            conversation_key, citation_id, version, chunk_no, chunk_id,
                            hashlib.sha256(chunk_text.encode("utf-8")).hexdigest(), chunk_text,
                            float(evidence_chunk.get("fusion_score") or 0),
                            float(evidence_chunk.get("bm25_score") or 0),
                            float(evidence_chunk.get("semantic_score") or 0), now,
                        ),
                    )
                if evidence_chunks:
                    item["evidence_chunks"] = evidence_chunks
            item["url"] = url
            item["citation_id"] = citation_id
            registered.append(item)
        return registered


def citation_ids_in_messages(messages: list[dict]) -> set[int]:
    """Collect source IDs still reachable from retained conversation messages."""
    values: set[int] = set()
    for message in messages or []:
        values.update(int(item) for item in _CITATION_RE.findall(str(message.get("content") or "")))
        for source in message.get("sources") or []:
            citation_id = source.get("citation_id")
            if isinstance(citation_id, int) and not isinstance(citation_id, bool) and citation_id > 0:
                values.add(citation_id)
    return values


def prune_conversation_sources(
    database: Path,
    conversation_key: str,
    keep_citation_ids: set[int] | None = None,
) -> dict[str, int]:
    """Remove source rows no longer reachable after edit, retry, or chat deletion."""
    database = Path(database)
    if not database.is_file():
        return {"source_evidence_chunks": 0, "source_versions": 0, "source_registry": 0}
    keep = sorted(
        value for value in (keep_citation_ids or set())
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
    )
    removed: dict[str, int] = {}
    with _lock, sqlite_connection(database, timeout=20) as connection:
        connection.execute("BEGIN IMMEDIATE")
        _ensure_schema(connection)
        suffix = ""
        parameters: list[object] = [conversation_key]
        if keep:
            suffix = " AND citation_id NOT IN (" + ",".join("?" for _ in keep) + ")"
            parameters.extend(keep)
        for table in ("source_evidence_chunks", "source_versions", "source_registry"):
            cursor = connection.execute(
                f"DELETE FROM {table} WHERE conversation_key=?{suffix}",
                parameters,
            )
            removed[table] = max(0, int(cursor.rowcount))
    return removed


def resolve_source_version(
    database: Path,
    conversation_key: str,
    citation_id: int,
    version_no: int | None = None,
) -> dict | None:
    """Resolve the immutable evidence snapshot behind one S citation."""
    database = Path(database)
    if not database.is_file():
        return None
    with _lock, sqlite_connection(database, timeout=20) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN IMMEDIATE")
        _ensure_schema(connection)
        parameters: list[object] = [conversation_key, int(citation_id)]
        version_filter = ""
        if version_no is not None:
            version_filter = " AND versions.version_no=?"
            parameters.append(int(version_no))
        row = connection.execute(
            """SELECT registry.canonical_url,versions.* FROM source_versions versions
               JOIN source_registry registry
                 ON registry.conversation_key=versions.conversation_key
                AND registry.citation_id=versions.citation_id
               WHERE versions.conversation_key=? AND versions.citation_id=?"""
            + version_filter
            + " ORDER BY versions.version_no DESC LIMIT 1",
            parameters,
        ).fetchone()
        if row is None:
            return None
        try:
            snapshot = zlib.decompress(bytes(row["snapshot_zlib"] or b"")).decode("utf-8")
        except (ValueError, zlib.error, UnicodeDecodeError):
            snapshot = str(row["excerpt"] or "")
        chunk_rows = connection.execute(
            """SELECT chunk_no,chunk_id,chunk_text,fusion_score,bm25_score,semantic_score
               FROM source_evidence_chunks
               WHERE conversation_key=? AND citation_id=? AND version_no=?
               ORDER BY chunk_no""",
            (conversation_key, int(citation_id), int(row["version_no"])),
        ).fetchall()
        return {
            "conversation_key": str(row["conversation_key"]),
            "citation_id": int(row["citation_id"]),
            "source_version": int(row["version_no"]),
            "url": str(row["canonical_url"]),
            "title": str(row["title"]),
            "content_sha256": str(row["content_sha256"]),
            "snapshot_text": snapshot,
            "snapshot_chars": int(row["snapshot_chars"] or len(snapshot)),
            "snapshot_complete": bool(row["snapshot_complete"]),
            "origin_content_chars": int(row["origin_content_chars"] or 0),
            "first_fetched_at": str(row["first_fetched_at"] or row["fetched_at"]),
            "last_seen_at": str(row["last_seen_at"] or row["fetched_at"]),
            "fetch_status": str(row["fetch_status"] or ""),
            "evidence_chunks": [
                {
                    "chunk_no": int(item[0]), "chunk_id": str(item[1]), "text": str(item[2]),
                    "fusion_score": float(item[3]), "bm25_score": float(item[4]),
                    "semantic_score": float(item[5]),
                }
                for item in chunk_rows
            ],
        }
