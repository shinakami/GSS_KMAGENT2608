import sqlite3

from src.bdbu_agent.source_registry import (
    citation_ids_in_messages,
    prune_conversation_sources,
    register_sources,
    resolve_source_version,
)


def test_source_ids_are_permanent_within_each_conversation(tmp_path):
    database = tmp_path / "sources.sqlite3"
    first = register_sources(database, "chat-a", [
        {"url": "https://example.com/page?utm_source=test", "title": "First"},
        {"url": "https://example.org/other", "title": "Second"},
    ])
    later = register_sources(database, "chat-a", [
        {"url": "https://example.org/other", "title": "Updated"},
        {"url": "https://example.net/new", "title": "Third"},
    ])
    another_chat = register_sources(database, "chat-b", [
        {"url": "https://example.org/other", "title": "Independent"},
    ])

    assert [item["citation_id"] for item in first] == [1, 2]
    assert [item["citation_id"] for item in later] == [2, 3]
    assert another_chat[0]["citation_id"] == 1


def test_source_registry_preserves_each_cited_content_revision(tmp_path):
    database = tmp_path / "sources.sqlite3"
    first = register_sources(database, "chat-a", [{
        "url": "https://example.com/report", "title": "Report",
        "full_text": "第一版資料為 10。", "fetch_status": "ok",
    }])[0]
    second = register_sources(database, "chat-a", [{
        "url": "https://example.com/report", "title": "Report updated",
        "full_text": "第二版資料為 20。", "fetch_status": "ok",
    }])[0]

    assert first["citation_id"] == second["citation_id"] == 1
    assert first["content_sha256"] != second["content_sha256"]
    assert (first["source_version"], second["source_version"]) == (1, 2)
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT excerpt FROM source_versions WHERE conversation_key='chat-a' ORDER BY fetched_at,content_sha256"
        ).fetchall()
    assert {row[0] for row in rows} == {"第一版資料為 10。", "第二版資料為 20。"}


def test_source_versions_are_immutable_and_resolvable_with_full_snapshot(tmp_path):
    database = tmp_path / "sources.sqlite3"
    first = register_sources(database, "chat-a", [{
        "url": "https://example.com/spec", "title": "Original",
        "full_text": "A" * 2500, "content_chars": 2500, "fetch_status": "ok",
    }])[0]
    second = register_sources(database, "chat-a", [{
        "url": "https://example.com/spec", "title": "Changed title",
        "full_text": "B" * 3000, "content_chars": 4000, "fetch_status": "ok",
    }])[0]
    repeated_first = register_sources(database, "chat-a", [{
        "url": "https://example.com/spec", "title": "Later title",
        "full_text": "A" * 2500, "content_chars": 2500, "fetch_status": "ok",
    }])[0]

    assert (first["source_version"], second["source_version"], repeated_first["source_version"]) == (1, 2, 1)
    version_one = resolve_source_version(database, "chat-a", first["citation_id"], 1)
    version_two = resolve_source_version(database, "chat-a", first["citation_id"], 2)
    assert version_one["title"] == "Original"
    assert version_one["snapshot_text"] == "A" * 2500
    assert version_one["snapshot_complete"] is True
    assert version_two["snapshot_text"] == "B" * 3000
    assert version_two["snapshot_complete"] is False
    assert version_two["origin_content_chars"] == 4000


def test_source_registry_rejects_missing_or_non_http_urls(tmp_path):
    database = tmp_path / "sources.sqlite3"
    result = register_sources(database, "chat-a", [
        {"url": "", "title": "missing", "snippet": "x"},
        {"url": "file:///tmp/private", "title": "local", "snippet": "y"},
    ])

    assert [item["citation_id"] for item in result] == [None, None]
    assert resolve_source_version(database, "chat-a", 1) is None


def test_legacy_source_registry_migrates_without_losing_the_old_excerpt(tmp_path):
    database = tmp_path / "sources.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE source_registry(
                conversation_key TEXT NOT NULL,canonical_url TEXT NOT NULL,
                citation_id INTEGER NOT NULL,title TEXT NOT NULL,
                first_seen TEXT NOT NULL,last_seen TEXT NOT NULL,
                PRIMARY KEY(conversation_key,canonical_url),
                UNIQUE(conversation_key,citation_id))"""
        )
        connection.execute(
            """CREATE TABLE source_versions(
                conversation_key TEXT NOT NULL,citation_id INTEGER NOT NULL,
                content_sha256 TEXT NOT NULL,fetched_at TEXT NOT NULL,title TEXT NOT NULL,
                excerpt TEXT NOT NULL,fetch_status TEXT NOT NULL DEFAULT '',
                content_chars INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(conversation_key,citation_id,content_sha256))"""
        )
        connection.execute(
            "INSERT INTO source_registry VALUES(?,?,?,?,?,?)",
            ("chat-a", "https://example.com/legacy", 1, "Legacy", "2025-01-01", "2025-01-01"),
        )
        connection.execute(
            "INSERT INTO source_versions VALUES(?,?,?,?,?,?,?,?)",
            ("chat-a", 1, "old-hash", "2025-01-01", "Legacy", "舊版摘要", "ok", 9000),
        )

    current = register_sources(database, "chat-a", [{
        "url": "https://example.com/legacy", "title": "Current",
        "full_text": "新版全文", "content_chars": 5, "fetch_status": "ok",
    }])[0]
    legacy = resolve_source_version(database, "chat-a", 1, 1)

    assert current["source_version"] == 2
    assert legacy["snapshot_text"] == "舊版摘要"
    assert legacy["snapshot_complete"] is False
    assert legacy["origin_content_chars"] == 9000


def test_source_registry_remaps_and_restores_selected_web_chunks(tmp_path):
    database = tmp_path / "sources.sqlite3"
    registered = register_sources(database, "chat-a", [{
        "citation_id": 99,
        "title": "A", "url": "https://example.com/a", "full_text": "complete evidence",
        "content_chars": len("complete evidence"), "fetch_status": "ok",
        "evidence_chunks": [{
            "citation_id": 99, "chunk_id": "S99-C1", "chunk_no": 1,
            "text": "complete evidence", "fusion_score": 0.9,
        }],
    }])[0]

    assert registered["citation_id"] == 1
    assert registered["evidence_chunks"][0]["chunk_id"] == "S1-C1"
    restored = resolve_source_version(database, "chat-a", 1)
    assert restored["evidence_chunks"][0]["chunk_id"] == "S1-C1"
    assert restored["evidence_chunks"][0]["text"] == "complete evidence"


def test_prune_sources_removes_only_unreachable_citations(tmp_path):
    database = tmp_path / "sources.sqlite3"
    register_sources(database, "chat-a", [
        {
            "url": "https://example.com/keep", "title": "Keep",
            "full_text": "kept evidence", "fetch_status": "ok",
            "evidence_chunks": [{"chunk_no": 1, "text": "kept evidence"}],
        },
        {
            "url": "https://example.com/drop", "title": "Drop",
            "full_text": "dropped evidence", "fetch_status": "ok",
            "evidence_chunks": [{"chunk_no": 1, "text": "dropped evidence"}],
        },
    ])
    messages = [{
        "role": "assistant", "content": "保留此主張。[S1]",
        "sources": [{"citation_id": 1}],
    }]

    keep = citation_ids_in_messages(messages)
    removed = prune_conversation_sources(database, "chat-a", keep)

    assert keep == {1}
    assert removed["source_registry"] == 1
    assert resolve_source_version(database, "chat-a", 1) is not None
    assert resolve_source_version(database, "chat-a", 2) is None


def test_prune_sources_clears_failed_run_ledger_when_no_message_references_it(tmp_path):
    database = tmp_path / "sources.sqlite3"
    register_sources(database, "chat-a", [{
        "url": "https://example.com/failed", "title": "Failed candidate",
        "full_text": "temporary evidence", "fetch_status": "ok",
    }])

    removed = prune_conversation_sources(database, "chat-a", set())

    assert removed["source_registry"] == 1
    assert resolve_source_version(database, "chat-a", 1) is None
