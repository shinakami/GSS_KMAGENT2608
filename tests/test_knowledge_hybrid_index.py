from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from src.bdbu_agent.chat_jobs import ChatJobCancelled
from src.bdbu_agent.knowledge_index import KnowledgeIndex


def test_knowledge_index_creates_fts5_and_vector_index(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "guide.txt").write_text("藥品供應監測與缺藥預警", encoding="utf-8")
    database = tmp_path / "index.sqlite3"
    index = KnowledgeIndex(database)
    index.refresh(knowledge)

    with sqlite3.connect(database) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
        vector = connection.execute("SELECT vector_json FROM chunks").fetchone()[0]

    assert "chunks_fts" in tables
    assert vector not in {"", "{}"}
    assert index.search("缺藥預警", top_k=1)[0]["source"] == "guide.txt"


def test_knowledge_index_uses_configured_semantic_embeddings(tmp_path, monkeypatch):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "semantic.txt").write_text("供應鏈風險預測", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="test-embedding")

    class FakeEmbeddings:
        def create(self, *, model, input):
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input])

    index._embedding_client = SimpleNamespace(embeddings=FakeEmbeddings())
    index.refresh(knowledge)

    result = index.search("完全不同的查詢", top_k=1)
    assert result[0]["source"] == "semantic.txt"
    assert result[0]["vector_backend"] == "semantic"
    assert index.embedding_backend == "openai-compatible:test-embedding"
    status = index.embedding_status()
    assert status["semantic_chunks"] == 1
    assert status["coverage_ratio"] == 1.0
    assert status["dimensions"] == 2


def test_failed_embedding_rebuild_preserves_existing_vectors(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "semantic.txt").write_text("供應鏈風險預測", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="embedding-v1")

    class GoodEmbeddings:
        def create(self, *, model, input):
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, 0.0]) for _ in input])

    index._embedding_client = SimpleNamespace(embeddings=GoodEmbeddings())
    index.refresh(knowledge)
    before = index.embedding_status()

    class FailedEmbeddings:
        def create(self, **_kwargs):
            raise ConnectionError("embedding service unavailable")

    index._embedding_client = SimpleNamespace(embeddings=FailedEmbeddings())
    result = index.rebuild_embeddings(force_refresh=True)
    after = index.embedding_status()

    assert result["status"] == "failed_preserved"
    assert after["semantic_chunks"] == before["semantic_chunks"] == 1


def test_embedding_rebuild_reuses_content_cache_by_default(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "semantic.txt").write_text("供應鏈風險預測", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="embedding-v1")
    calls = []

    class Embeddings:
        def create(self, *, model, input):
            calls.append(list(input))
            return SimpleNamespace(data=[
                SimpleNamespace(index=position, embedding=[1.0, 0.0])
                for position, _text in enumerate(input)
            ])

    index._embedding_client = SimpleNamespace(embeddings=Embeddings())
    index.refresh(knowledge)
    assert len(calls) == 1

    result = index.rebuild_embeddings()

    assert result["status"] == "up_to_date"
    assert result["updated_revisions"] == 0
    assert len(calls) == 1


def test_embedding_splits_long_inputs_and_pools_without_dropping_content(tmp_path):
    index = KnowledgeIndex(tmp_path / "index.sqlite3", embedding_model="embedding-v1")
    index.embedding_max_chars = 10
    index.embedding_batch_size = 2
    received = []

    class FakeEmbeddings:
        def create(self, *, model, input):
            received.extend(input)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=position, embedding=[float(len(text)), 1.0])
                    for position, text in enumerate(input)
                ]
            )

    index._embedding_client = SimpleNamespace(embeddings=FakeEmbeddings())
    source = "第一段內容。第二段內容。第三段內容。第四段內容。"
    vectors = index._embed_many([source])

    assert vectors is not None and len(vectors) == 1
    assert len(received) > 1
    assert all(len(item) <= 10 for item in received)
    assert "".join(received) == source
    assert abs(sum(value * value for value in vectors[0]) - 1.0) < 1e-6


def test_embedding_root_base_url_is_normalized_to_openai_v1(tmp_path):
    index = KnowledgeIndex(
        tmp_path / "index.sqlite3",
        embedding_model="embedding-v1",
        embedding_base_url="https://embedding.example.test",
    )

    assert index.embedding_base_url == "https://embedding.example.test/v1"


def test_section_query_embeddings_are_batched_once_for_many_searches(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_EMBEDDING_BATCH_SIZE", "2")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://different-llm/v1")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "guide.txt").write_text("供應鏈風險與系統需求", encoding="utf-8")
    index = KnowledgeIndex(
        tmp_path / "index.sqlite3",
        embedding_model="batch-query-test",
        embedding_base_url="http://embedding-batch/v1",
        embedding_api_key="x",
    )
    calls = []

    class Embeddings:
        def create(self, *, model, input):
            calls.append(list(input))
            return SimpleNamespace(data=[
                SimpleNamespace(index=position, embedding=[1.0, float(position + 1)])
                for position, _text in enumerate(input)
            ])

    index._embedding_client = SimpleNamespace(embeddings=Embeddings())
    index.refresh(knowledge)
    calls.clear()
    requests = [
        {"queries": [f"章節 {position}", "共通字"], "top_k": 2, "min_score": 0}
        for position in range(5)
    ]

    results = index.search_many_batch(requests)

    assert len(results) == 5
    assert len(calls) == 3
    assert [item for batch in calls for item in batch] == [
        f"章節 {position} 共通字" for position in range(5)
    ]


def test_vector_generation_invalidates_other_instance_cache_after_rebuild(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://different-llm/v1")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "semantic.txt").write_text("供應鏈風險預測", encoding="utf-8")
    database = tmp_path / "index.sqlite3"
    first = KnowledgeIndex(
        database,
        embedding_model="generation-test",
        embedding_base_url="http://generation-embedding/v1",
        embedding_api_key="x",
    )
    value = [1.0, 0.0]

    class Embeddings:
        def create(self, *, model, input):
            return SimpleNamespace(data=[
                SimpleNamespace(index=position, embedding=list(value))
                for position, _text in enumerate(input)
            ])

    first._embedding_client = SimpleNamespace(embeddings=Embeddings())
    first.refresh(knowledge)
    second = KnowledgeIndex(
        database,
        embedding_model="generation-test",
        embedding_base_url="http://generation-embedding/v1",
        embedding_api_key="x",
    )
    assert second._load_vector_rows()[0][5] == [1.0, 0.0]
    old_signature = second._vector_cache_signature

    value[:] = [0.0, 1.0]
    rebuilt = first.rebuild_embeddings(force_refresh=True)

    assert rebuilt["updated_revisions"] == 1
    assert second._load_vector_rows()[0][5] == [0.0, 1.0]
    assert second._vector_cache_signature != old_signature


def test_refresh_fast_path_avoids_reading_unchanged_file_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_KNOWLEDGE_HASH_AUDIT_SECONDS", "3600")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    source = knowledge / "unchanged.txt"
    source.write_text("不變的知識內容", encoding="utf-8")
    index = KnowledgeIndex(tmp_path / "index.sqlite3")
    index.refresh(knowledge)
    original_read_bytes = Path.read_bytes

    def guarded_read_bytes(path):
        if path.resolve() == source.resolve():
            raise AssertionError("未變更檔案不應在 fast path 重讀")
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)

    result = index.refresh(knowledge)

    assert result["status"] == "ready"
    assert result["changed"] == 0


def test_embedding_endpoint_revision_change_does_not_reuse_old_vectors(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://different-llm/v1")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "semantic.txt").write_text("供應鏈風險預測", encoding="utf-8")
    database = tmp_path / "index.sqlite3"

    def client_for(vector, calls):
        class Embeddings:
            def create(self, *, model, input):
                calls.append(list(input))
                return SimpleNamespace(data=[
                    SimpleNamespace(index=position, embedding=list(vector))
                    for position, _text in enumerate(input)
                ])
        return SimpleNamespace(embeddings=Embeddings())

    first_calls = []
    first = KnowledgeIndex(
        database,
        embedding_model="same-model",
        embedding_base_url="http://embedding-a/v1",
        embedding_api_key="x",
    )
    first._embedding_client = client_for([1.0, 0.0], first_calls)
    first.refresh(knowledge)

    second_calls = []
    second = KnowledgeIndex(
        database,
        embedding_model="same-model",
        embedding_base_url="http://embedding-b/v1",
        embedding_api_key="x",
    )
    second._embedding_client = client_for([0.0, 1.0], second_calls)
    result = second.refresh(knowledge)

    with sqlite3.connect(database) as connection:
        stored_identity, vector_json = connection.execute(
            "SELECT embedding_model,embedding_json FROM chunks"
        ).fetchone()
    assert result["changed"] == 1
    assert second_calls
    assert stored_identity == second.embedding_identity
    assert vector_json == "[0.0,1.0]"


def test_search_many_propagates_cancellation_to_query_embedding(tmp_path):
    index = KnowledgeIndex(
        tmp_path / "index.sqlite3",
        embedding_model="cancel-test",
        embedding_base_url="http://cancel-embedding/v1",
        embedding_api_key="x",
    )
    observed = []

    def cancelled():
        return False

    def cancelled_embed(texts, **kwargs):
        observed.append((list(texts), kwargs.get("cancelled")))
        raise ChatJobCancelled()

    index._embed_many = cancelled_embed

    with pytest.raises(ChatJobCancelled):
        index.search_many(["需求分析"], cancelled=cancelled)
    assert observed == [(["需求分析"], cancelled)]
