"""Permanent per-conversation citation IDs."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

from .web_search import canonical_url


_lock = threading.RLock()


def register_sources(database: Path, conversation_key: str, sources: list[dict]) -> list[dict]:
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")
    with _lock, sqlite3.connect(database, timeout=20) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS source_registry(
                conversation_key TEXT NOT NULL, canonical_url TEXT NOT NULL,
                citation_id INTEGER NOT NULL, title TEXT NOT NULL,
                first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
                PRIMARY KEY(conversation_key,canonical_url),
                UNIQUE(conversation_key,citation_id)
            )"""
        )
        next_id = connection.execute(
            "SELECT COALESCE(MAX(citation_id),0)+1 FROM source_registry WHERE conversation_key=?",
            (conversation_key,),
        ).fetchone()[0]
        registered = []
        for source in sources:
            item = dict(source)
            url = canonical_url(str(item.get("url", "")))
            row = connection.execute(
                "SELECT citation_id FROM source_registry WHERE conversation_key=? AND canonical_url=?",
                (conversation_key, url),
            ).fetchone()
            if row:
                citation_id = row[0]
                connection.execute(
                    "UPDATE source_registry SET title=?,last_seen=? WHERE conversation_key=? AND canonical_url=?",
                    (str(item.get("title") or url), now, conversation_key, url),
                )
            else:
                citation_id = next_id
                next_id += 1
                connection.execute(
                    "INSERT INTO source_registry VALUES(?,?,?,?,?,?)",
                    (conversation_key, url, citation_id, str(item.get("title") or url), now, now),
                )
            item["url"] = url
            item["citation_id"] = citation_id
            registered.append(item)
    return registered
