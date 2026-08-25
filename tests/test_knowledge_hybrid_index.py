import sqlite3
from types import SimpleNamespace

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
    result = index.rebuild_embeddings()
    after = index.embedding_status()

    assert result["status"] == "failed_preserved"
    assert after["semantic_chunks"] == before["semantic_chunks"] == 1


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
