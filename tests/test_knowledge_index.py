import hashlib
import sqlite3
from types import SimpleNamespace

from src.bdbu_agent.knowledge_index import (
    KnowledgeIndex,
    embedding_rebuild_succeeded,
    is_legacy_embedding_up_to_date_error,
    shared_knowledge_index,
)


def test_embedding_rebuild_up_to_date_is_a_successful_noop():
    assert embedding_rebuild_succeeded({"status": "up_to_date"}) is True
    assert embedding_rebuild_succeeded({"status": "rebuilt"}) is True
    assert embedding_rebuild_succeeded({"status": "failed"}) is False
    assert is_legacy_embedding_up_to_date_error(
        "semantic index is already up to date &#x20;"
    ) is True
    assert is_legacy_embedding_up_to_date_error("connection failed") is False


def test_shared_knowledge_index_reuses_the_warm_service(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_EMBEDDING_MODEL", raising=False)
    database = tmp_path / "knowledge.sqlite3"

    first = shared_knowledge_index(database)
    second = shared_knowledge_index(database)

    assert first is second


def test_knowledge_index_only_reindexes_changed_files(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    source = knowledge / "policy.txt"
    source.write_text("藥品供應智慧監測系統需要庫存預警。", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3")

    first = index.refresh(knowledge)
    second = index.refresh(knowledge)

    assert first["changed"] == 1
    assert second["changed"] == 0
    assert index.search("庫存預警", top_k=3)[0]["source"] == "policy.txt"
    assert index.search("庫存預警", top_k=3)[0]["knowledge_id"].startswith("K")
    assert len(index.search("庫存預警", top_k=3)[0]["knowledge_id"]) == 13


def test_knowledge_index_removes_deleted_sources(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    source = knowledge / "old.txt"
    source.write_text("過期資料", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3")
    index.refresh(knowledge)
    source.unlink()

    stats = index.refresh(knowledge)

    assert stats["removed"] == 1
    assert index.search("過期資料") == []


def test_knowledge_index_does_not_return_unmatched_lexical_noise(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "inventory.txt").write_text("藥品庫存預警與採購通知", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3")
    index.refresh(knowledge)

    assert index.search("海洋氣象觀測") == []


def test_search_many_limits_one_source_and_keeps_source_diversity(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "a.txt").write_text("系統安全權限驗證與稽核紀錄", encoding="utf-8")
    (knowledge / "b.txt").write_text("系統安全加密與身分驗證規範", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3")
    index.refresh(knowledge)

    results = index.search_many(["系統安全", "身分驗證"], top_k=4, per_source_limit=1)

    assert {item["source"] for item in results} == {"a.txt", "b.txt"}


def test_knowledge_id_survives_rename_but_changes_for_new_content_revision(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    original = knowledge / "original.txt"
    original.write_text("藥品供應監測包含庫存預警。", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="off")
    index.refresh(knowledge)
    first_id = index.search("庫存預警", top_k=1)[0]["knowledge_id"]

    renamed = knowledge / "renamed.txt"
    original.rename(renamed)
    index.refresh(knowledge)
    renamed_result = index.search("庫存預警", top_k=1)[0]
    assert renamed_result["knowledge_id"] == first_id
    assert renamed_result["source"] == "renamed.txt"

    renamed.write_text("藥品供應監測包含國際缺藥風險。", encoding="utf-8")
    index.refresh(knowledge)
    revised_id = index.search("國際缺藥風險", top_k=1)[0]["knowledge_id"]
    assert revised_id != first_id


def test_fts_rank_keeps_more_relevant_repeated_term_ahead(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "strong.txt").write_text(
        "庫存預警 庫存預警 庫存預警 藥品供應", encoding="utf-8"
    )
    (knowledge / "weak.txt").write_text(
        "庫存預警 一般行政資料與其他說明", encoding="utf-8"
    )
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="off")
    index.refresh(knowledge)

    results = index.search("庫存預警", top_k=2)

    assert results[0]["source"] == "strong.txt"


def test_multi_query_retrieval_embeds_one_canonical_query(tmp_path, monkeypatch):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "policy.txt").write_text(
        "系統安全包含身分驗證、權限與稽核。", encoding="utf-8"
    )
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="off")
    index.refresh(knowledge)
    index.embedding_model = "fake-embedding"
    calls = []

    def fake_embed(texts, **_kwargs):
        calls.append(list(texts))
        return [[1.0, 0.0] for _text in texts]

    monkeypatch.setattr(index, "_embed_many", fake_embed)
    index._search_many_native(["系統安全", "身分驗證", "角色權限"], top_k=3)

    assert len(calls) == 1
    assert len(calls[0]) == 1
    assert all(term in calls[0][0] for term in ("系統安全", "身分驗證", "角色權限"))


def test_old_knowledge_ids_remain_resolvable_after_revision_and_delete(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    source = knowledge / "policy.txt"
    source.write_text("舊版規範要求庫存預警。", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="off")
    index.refresh(knowledge)
    old_id = index.search("舊版庫存預警", top_k=1)[0]["knowledge_id"]

    source.write_text("新版規範要求國際缺藥通知。", encoding="utf-8")
    index.refresh(knowledge)
    new_id = index.search("國際缺藥通知", top_k=1)[0]["knowledge_id"]

    old_revision = index.resolve_knowledge_id(old_id)
    assert old_revision is not None
    assert old_revision["active"] is False
    assert "舊版規範" in old_revision["text"]
    assert index.resolve_knowledge_id(new_id)["active"] is True

    source.unlink()
    index.refresh(knowledge)
    assert index.resolve_knowledge_id(new_id)["active"] is False


def test_embedding_rebuild_uses_content_hash_compare_and_swap(tmp_path, monkeypatch):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "policy.txt").write_text("舊版資料內容。", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="embedding-v1")

    class GoodEmbeddings:
        def create(self, *, model, input):
            return SimpleNamespace(data=[
                SimpleNamespace(index=position, embedding=[1.0, 0.0])
                for position, _text in enumerate(input)
            ])

    index._embedding_client = SimpleNamespace(embeddings=GoodEmbeddings())
    index.refresh(knowledge)
    replacement = "並行更新後的新版資料。"
    replacement_hash = hashlib.sha256(replacement.encode("utf-8")).hexdigest()

    def race_refresh(_texts, **_kwargs):
        with sqlite3.connect(index.database) as connection:
            connection.execute(
                "UPDATE chunks SET text=?,content_sha256=?,embedding_json='[]'",
                (replacement, replacement_hash),
            )
        return [[0.0, 1.0]]

    monkeypatch.setattr(index, "_embed_many", race_refresh)
    result = index.rebuild_embeddings(force_refresh=True)

    assert result["status"] == "partial"
    assert result["skipped_changed_revisions"] == 1
    with sqlite3.connect(index.database) as connection:
        stored = connection.execute(
            "SELECT text,content_sha256,embedding_json FROM chunks"
        ).fetchone()
    assert stored == (replacement, replacement_hash, "[]")


def test_refresh_reports_configured_embedding_failure_as_partial(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "policy.txt").write_text("語意服務失敗時仍要有詞彙索引。", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="embedding-v1")

    class FailedEmbeddings:
        def create(self, **_kwargs):
            raise ConnectionError("embedding offline")

    index._embedding_client = SimpleNamespace(embeddings=FailedEmbeddings())
    status = index.refresh(knowledge)

    assert status["status"] == "partial"
    assert any(item["stage"] == "embedding" for item in status["errors"])
    assert index.search("詞彙索引", top_k=1)[0]["source"] == "policy.txt"


def test_maintenance_lock_is_shared_by_indexes_for_the_same_database(tmp_path):
    database = tmp_path / "index.sqlite3"
    first = KnowledgeIndex(database, llamaindex_mode="off")
    second = KnowledgeIndex(database, llamaindex_mode="off")

    assert first._maintenance_lock is second._maintenance_lock


def test_legacy_active_chunks_are_migrated_into_revision_history(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    source_path = str((tmp_path / "legacy.txt").resolve())
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE files(
                path TEXT PRIMARY KEY,source TEXT NOT NULL,size INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,sha256 TEXT NOT NULL,index_version INTEGER NOT NULL DEFAULT 0
            )"""
        )
        connection.execute(
            """CREATE TABLE chunks(
                path TEXT NOT NULL,chunk_no INTEGER NOT NULL,source TEXT NOT NULL,
                text TEXT NOT NULL,terms_json TEXT NOT NULL,
                PRIMARY KEY(path,chunk_no)
            )"""
        )
        connection.execute(
            """CREATE VIRTUAL TABLE chunks_fts USING fts5(
                path UNINDEXED,chunk_no UNINDEXED,source UNINDEXED,text,search_terms,
                tokenize='unicode61'
            )"""
        )
        connection.execute(
            "INSERT INTO files VALUES(?,?,?,?,?,?)",
            (source_path, "legacy.txt", 10, 1, "file-hash", 0),
        )
        connection.execute(
            "INSERT INTO chunks VALUES(?,?,?,?,?)",
            (source_path, 0, "legacy.txt", "舊版庫存預警資料", "[]"),
        )

    index = KnowledgeIndex(database, llamaindex_mode="off")
    with sqlite3.connect(database) as connection:
        knowledge_id = connection.execute("SELECT knowledge_id FROM chunks").fetchone()[0]

    revision = index.resolve_knowledge_id(knowledge_id)
    assert revision is not None
    assert revision["active"] is True
    assert revision["text"] == "舊版庫存預警資料"
