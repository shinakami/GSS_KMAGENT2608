from types import SimpleNamespace

from src.bdbu_agent.embedding_service import EmbeddingService


def test_embedding_service_batches_and_reuses_durable_cache(tmp_path):
    calls = []

    class FakeEmbeddings:
        def create(self, *, model, input):
            calls.append(list(input))
            return SimpleNamespace(data=[
                SimpleNamespace(index=index, embedding=[float(len(text)), 1.0])
                for index, text in enumerate(input)
            ])

    client = SimpleNamespace(embeddings=FakeEmbeddings())
    service = EmbeddingService(
        model="embedding-test",
        base_url="http://invalid/v1",
        api_key="test",
        cache_database=tmp_path / "cache.sqlite3",
        batch_size=2,
    )
    vectors, first = service.embed_many(["a", "bb", "ccc"], client_override=client)
    assert len(vectors) == 3
    assert first["batches"] == 2
    assert first["cache_hits"] == 0
    cached_vectors, second = service.embed_many(["a", "bb", "ccc"], client_override=client)
    assert cached_vectors == vectors
    assert second["cache_hits"] == 3
    assert len(calls) == 2

