import multiprocessing
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.bdbu_agent.embedding_service import EmbeddingService
from src.bdbu_agent.llm_client import MODEL_PRIORITY_STANDARD, _CrossProcessModelLease


def _hold_model_service_lease(database, service_key, ready, release):
    lease = _CrossProcessModelLease(
        database=Path(database), service_key=service_key
    )
    lease.acquire(
        priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None
    )
    ready.set()
    try:
        release.wait(10)
    finally:
        lease.release()


def _populate_embedding_cache_before_releasing_lease(
    queue_database,
    service_key,
    cache_database,
    base_url,
    ready,
    release,
):
    lease = _CrossProcessModelLease(
        database=Path(queue_database),
        service_key=service_key,
    )
    lease.acquire(
        priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None
    )
    ready.set()
    try:
        release.wait(10)
        service = EmbeddingService(
            model="embedding",
            base_url=base_url,
            api_key="x",
            cache_database=Path(cache_database),
        )
        service._save_cached([("same-query", [9.0, 1.0])], input_kind="query")
    finally:
        lease.release()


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


def test_embedding_cache_is_namespaced_by_endpoint_and_rejects_non_finite_vectors(tmp_path):
    calls = []

    class FakeEmbeddings:
        def __init__(self, value):
            self.value = value

        def create(self, *, model, input):
            calls.append((model, tuple(input), self.value))
            return SimpleNamespace(data=[
                SimpleNamespace(index=index, embedding=[self.value, 1.0])
                for index, _text in enumerate(input)
            ])

    first = EmbeddingService(
        model="same-name", base_url="http://endpoint-a/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3",
    )
    second = EmbeddingService(
        model="same-name", base_url="http://endpoint-b/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3",
    )
    assert first.embed_many(
        ["內容"], client_override=SimpleNamespace(embeddings=FakeEmbeddings(1.0))
    )[0] == [[1.0, 1.0]]
    assert second.embed_many(
        ["內容"], client_override=SimpleNamespace(embeddings=FakeEmbeddings(2.0))
    )[0] == [[2.0, 1.0]]
    assert first.cache_namespace != second.cache_namespace
    assert len(calls) == 2

    broken = EmbeddingService(
        model="broken", base_url="http://endpoint/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3",
    )
    try:
        broken.embed_many(
            ["內容"], client_override=SimpleNamespace(embeddings=FakeEmbeddings(float("nan")))
        )
    except ValueError as exc:
        assert "invalid vector" in str(exc)
    else:
        raise AssertionError("non-finite embedding must be rejected")


def test_cached_embedding_is_not_blocked_by_an_unrelated_slow_miss(tmp_path):
    service = EmbeddingService(
        model="embedding", base_url="http://endpoint/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3", batch_size=1,
    )

    class FastEmbeddings:
        def create(self, *, model, input):
            return SimpleNamespace(data=[
                SimpleNamespace(index=index, embedding=[1.0, float(len(text))])
                for index, text in enumerate(input)
            ])

    service.embed_many(
        ["cached"], client_override=SimpleNamespace(embeddings=FastEmbeddings())
    )
    slow_started = threading.Event()
    slow_release = threading.Event()

    class SlowEmbeddings:
        def create(self, *, model, input):
            slow_started.set()
            assert slow_release.wait(3)
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[2.0, 1.0])])

    slow_thread = threading.Thread(
        target=lambda: service.embed_many(
            ["slow"], client_override=SimpleNamespace(embeddings=SlowEmbeddings())
        )
    )
    slow_thread.start()
    assert slow_started.wait(1)

    cached_done = threading.Event()
    cached_result = []

    def read_cached():
        cached_result.extend(service.embed_many(
            ["cached"], client_override=SimpleNamespace(embeddings=SlowEmbeddings())
        )[0])
        cached_done.set()

    cached_thread = threading.Thread(target=read_cached)
    cached_thread.start()
    try:
        assert cached_done.wait(0.5), "a cache hit waited behind an unrelated endpoint request"
        assert cached_result == [[1.0, 6.0]]
    finally:
        slow_release.set()
        slow_thread.join(3)
        cached_thread.join(3)


def test_same_missing_embedding_uses_one_inflight_producer(tmp_path):
    service = EmbeddingService(
        model="embedding", base_url="http://endpoint/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3", batch_size=1,
    )
    request_started = threading.Event()
    release_request = threading.Event()
    calls = []

    class SlowEmbeddings:
        def create(self, *, model, input):
            calls.append(tuple(input))
            request_started.set()
            assert release_request.wait(3)
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0, 1.0])])

    client = SimpleNamespace(embeddings=SlowEmbeddings())
    results = []
    first = threading.Thread(target=lambda: results.append(service.embed_many(["same"], client_override=client)[0]))
    second = threading.Thread(target=lambda: results.append(service.embed_many(["same"], client_override=client)[0]))
    first.start()
    assert request_started.wait(1)
    second.start()
    release_request.set()
    first.join(3)
    second.join(3)

    assert calls == [("same",)]
    assert results == [[[3.0, 1.0]], [[3.0, 1.0]]]


def test_cancelled_waiter_stops_without_cancelling_inflight_producer(tmp_path):
    service = EmbeddingService(
        model="embedding", base_url="http://endpoint/v1", api_key="x",
        cache_database=tmp_path / "cache.sqlite3", batch_size=1,
    )
    request_started = threading.Event()
    release_request = threading.Event()

    class SlowEmbeddings:
        def create(self, *, model, input):
            request_started.set()
            assert release_request.wait(3)
            return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[3.0, 1.0])])

    client = SimpleNamespace(embeddings=SlowEmbeddings())
    producer_result = []
    producer = threading.Thread(
        target=lambda: producer_result.append(
            service.embed_many(["same"], client_override=client)[0]
        )
    )
    producer.start()
    assert request_started.wait(1)

    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        service.embed_many(
            ["same"], client_override=client, cancelled=cancelled.is_set
        )

    release_request.set()
    producer.join(3)
    assert producer_result == [[[3.0, 1.0]]]


def test_same_endpoint_embedding_shares_total_capacity_with_llm(tmp_path, monkeypatch):
    base_url = "http://shared-model-service/v1"
    queue_database = tmp_path / "model-queue.sqlite3"
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", base_url)
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(queue_database))
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_hold_model_service_lease,
        args=(
            str(queue_database),
            "http://shared-model-service/v1",
            ready,
            release,
        ),
    )
    process.start()
    assert ready.wait(5), "child process did not acquire the LLM service lease"

    endpoint_called = threading.Event()
    results = []
    errors = []

    class Embeddings:
        def create(self, *, model, input):
            endpoint_called.set()
            return SimpleNamespace(data=[
                SimpleNamespace(index=index, embedding=[1.0, 0.0])
                for index, _text in enumerate(input)
            ])

    service = EmbeddingService(
        model="embedding",
        base_url=base_url,
        api_key="x",
        cache_database=tmp_path / "embedding-cache.sqlite3",
    )

    def embed():
        try:
            results.append(service.embed_many(
                ["查詢"], client_override=SimpleNamespace(embeddings=Embeddings()),
                input_kind="query",
            )[0])
        except Exception as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    thread = threading.Thread(target=embed)
    thread.start()
    try:
        assert not endpoint_called.wait(0.4), (
            "embedding bypassed the shared physical endpoint capacity"
        )
        release.set()
        thread.join(5)
        process.join(5)
        assert endpoint_called.is_set()
        assert errors == []
        assert results == [[[1.0, 0.0]]]
        assert process.exitcode == 0
    finally:
        release.set()
        thread.join(2)
        process.join(2)
        if process.is_alive():
            process.terminate()
            process.join(2)


def test_embedding_rechecks_cross_process_cache_after_waiting_in_service_queue(
    tmp_path, monkeypatch
):
    base_url = "http://shared-cache-service/v1"
    queue_database = tmp_path / "model-queue.sqlite3"
    cache_database = tmp_path / "embedding-cache.sqlite3"
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", base_url)
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(queue_database))
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    release = context.Event()
    process = context.Process(
        target=_populate_embedding_cache_before_releasing_lease,
        args=(
            str(queue_database),
            base_url,
            str(cache_database),
            base_url,
            ready,
            release,
        ),
    )
    process.start()
    assert ready.wait(5)

    endpoint_calls = []

    class Embeddings:
        def create(self, *, model, input):
            endpoint_calls.append(list(input))
            return SimpleNamespace(data=[
                SimpleNamespace(index=0, embedding=[1.0, 0.0])
            ])

    service = EmbeddingService(
        model="embedding",
        base_url=base_url,
        api_key="x",
        cache_database=cache_database,
    )
    results = []
    errors = []

    def embed():
        try:
            results.append(service.embed_many(
                ["same-query"],
                client_override=SimpleNamespace(embeddings=Embeddings()),
                input_kind="query",
            )[0])
        except Exception as exc:  # pragma: no cover - assertion aid
            errors.append(exc)

    thread = threading.Thread(target=embed)
    thread.start()
    try:
        for _attempt in range(200):
            with sqlite3.connect(queue_database) as connection:
                queued = connection.execute(
                    "SELECT COUNT(*) FROM model_queue_tickets"
                ).fetchone()[0]
            if queued:
                break
            time.sleep(0.01)
        else:
            raise AssertionError("embedding request did not wait in the service queue")
        release.set()
        thread.join(5)
        process.join(5)
        assert errors == []
        assert results == [[[9.0, 1.0]]]
        assert endpoint_calls == []
        assert process.exitcode == 0
    finally:
        release.set()
        thread.join(2)
        process.join(2)
        if process.is_alive():
            process.terminate()
            process.join(2)
