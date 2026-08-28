import json
from types import SimpleNamespace

from src.bdbu_agent.knowledge_index import KnowledgeIndex
from src.bdbu_agent.llamaindex_retrieval import LlamaIndexRetrievalAdapter
from src.bdbu_agent.llamaindex_models import BDBUEmbeddingAdapter, build_openai_like_llm


def _knowledge_folder(tmp_path):
    folder = tmp_path / "knowledge"
    folder.mkdir()
    (folder / "security.txt").write_text(
        "系統安全設計包含身分驗證、角色權限、資料加密與稽核紀錄。", encoding="utf-8"
    )
    (folder / "inventory.txt").write_text(
        "藥品供應監測包含庫存預警、採購通知與缺藥風險。", encoding="utf-8"
    )
    (folder / "database.txt").write_text(
        "資料庫規格定義備份排程、還原演練及異地復原。", encoding="utf-8"
    )
    return folder


def test_hybrid_retrieval_preserves_permanent_knowledge_ids(tmp_path):
    folder = _knowledge_folder(tmp_path)
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="hybrid")
    index.refresh(folder)
    native_id = index.search("身分驗證", top_k=1)[0]["knowledge_id"]

    results = index.search_many(["身分驗證", "角色權限"], top_k=3)

    assert results[0]["knowledge_id"] == native_id
    assert results[0]["source"] == "security.txt"
    assert results[0]["retrieval_backends"] == ["native", "llamaindex-bm25"]
    assert index.llamaindex_status()["last_audit"]["status"] == "ready"


def test_shadow_mode_returns_native_order_and_writes_privacy_safe_metrics(tmp_path):
    folder = _knowledge_folder(tmp_path)
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="shadow")
    index.refresh(folder)
    expected = index._search_many_native(["庫存預警"], top_k=3)

    actual = index.search_many(["庫存預警"], top_k=3)

    assert actual == expected
    audit_path = tmp_path / "retrieval_shadow.jsonl"
    payload = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert payload["mode"] == "shadow"
    assert "庫存預警" not in audit_path.read_text(encoding="utf-8")
    assert "inventory.txt" not in audit_path.read_text(encoding="utf-8")


def test_bm25_index_is_cached_then_rebuilt_after_knowledge_change(tmp_path):
    folder = _knowledge_folder(tmp_path)
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="hybrid")
    refresh = index.refresh(folder)

    assert refresh["retrieval"]["index_rebuilt"] is True
    index.search_many(["備份還原"], top_k=3)
    assert index.retrieval_last_audit["index_rebuilt"] is False
    index.search_many(["備份還原"], top_k=3)
    assert index.retrieval_last_audit["index_rebuilt"] is False

    (folder / "api.txt").write_text("API 介接規格包含 OAuth 授權與錯誤碼。", encoding="utf-8")
    refresh = index.refresh(folder)
    assert refresh["retrieval"]["index_rebuilt"] is True
    results = index.search_many(["API 介接規格"], top_k=3)
    assert index.retrieval_last_audit["index_rebuilt"] is False
    assert results[0]["source"] == "api.txt"


def test_llamaindex_failure_falls_back_to_native_results(tmp_path, monkeypatch):
    folder = _knowledge_folder(tmp_path)
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="hybrid")
    index.refresh(folder)
    expected = index._search_many_native(["系統安全"], top_k=3)

    class FailedAdapter:
        def fuse(self, *_args, **_kwargs):
            raise RuntimeError("bm25 unavailable")

    monkeypatch.setattr(index, "_get_llamaindex_adapter", lambda: FailedAdapter())
    actual = index.search_many(["系統安全"], top_k=3)

    assert actual == expected
    assert index.retrieval_last_audit["status"] == "fallback"
    assert "bm25 unavailable" in index.llamaindex_status()["error"]


def test_per_job_retrieval_mode_overrides_later_mutable_index_mode(tmp_path, monkeypatch):
    folder = _knowledge_folder(tmp_path)
    index = KnowledgeIndex(tmp_path / "index.sqlite3", llamaindex_mode="hybrid")
    index.refresh(folder)
    monkeypatch.setattr(
        index,
        "_get_llamaindex_adapter",
        lambda: (_ for _ in ()).throw(AssertionError("hybrid must not run")),
    )

    results = index.search_many(
        ["系統安全"], top_k=3, retrieval_mode="off"
    )

    assert results
    assert index.retrieval_last_audit["mode"] == "off"


def test_existing_embedding_service_can_be_reused_by_llamaindex():
    class FakeService:
        model = "embedding-test"
        batch_size = 4

        def embed_many(self, texts):
            return [[float(len(text)), 1.0] for text in texts], {"cache_hits": 0}

    adapter = BDBUEmbeddingAdapter(FakeService())

    assert adapter.get_query_embedding("abc") == [3.0, 1.0]
    assert adapter.get_text_embedding_batch(["a", "abcd"]) == [[1.0, 1.0], [4.0, 1.0]]


def test_openai_like_adapter_uses_local_endpoint_without_calling_it():
    llm = build_openai_like_llm(
        model="gemma-4-31b",
        base_url="https://local.example/v1",
        api_key="test-key",
        timeout=123,
        context_window=65536,
    )

    assert llm.model == "gemma-4-31b"
    assert llm.api_base == "https://local.example/v1"
    assert llm.context_window == 65536


def test_hybrid_fusion_can_add_a_bm25_only_candidate(tmp_path, monkeypatch):
    adapter = LlamaIndexRetrievalAdapter(tmp_path / "unused.sqlite3", tokenizer=lambda value: value.split())
    native = [
        {
            "knowledge_id": f"K{index:012X}", "source": "native.txt", "chunk_no": index,
            "text": f"native {index}", "score": 0.9 - index * 0.01,
        }
        for index in range(1, 9)
    ]
    novel = {
        "knowledge_id": "KFFFFFFFFFFFF", "source": "lexical.txt", "chunk_no": 0,
        "text": "exact specialist term", "score": 0.8, "bm25_score": 10.0,
        "bm25_rank": 1, "matched_queries": ["specialist"],
        "retrieval_backends": ["llamaindex-bm25"],
    }
    monkeypatch.setattr(adapter, "_bm25_results", lambda _queries: ([novel], False))

    results, _audit = adapter.fuse(
        ["specialist"], native, top_k=4, max_chars=10_000, per_source_limit=8
    )

    assert any(item["knowledge_id"] == "KFFFFFFFFFFFF" for item in results)


def test_internal_bm25_failure_still_enforces_public_result_limits(tmp_path, monkeypatch):
    adapter = LlamaIndexRetrievalAdapter(tmp_path / "unused.sqlite3", tokenizer=lambda value: value.split())
    native = [
        {
            "knowledge_id": f"K{index:012X}",
            "source": "a.txt" if index < 5 else "b.txt",
            "chunk_no": index,
            "text": "aaaa" if index < 5 else "bbbb",
            "score": 0.5,
        }
        for index in range(1, 7)
    ]
    monkeypatch.setattr(
        adapter, "_bm25_results",
        lambda _queries: (_ for _ in ()).throw(RuntimeError("bm25 broken")),
    )

    results, audit = adapter.fuse(
        ["query"], native, top_k=3, max_chars=8, per_source_limit=1
    )

    assert audit["status"] == "fallback"
    assert len(results) == 2
    assert sum(len(item["text"]) for item in results) <= 8
    assert {item["source"] for item in results} == {"a.txt", "b.txt"}


def test_bm25_retrieval_uses_matching_record_snapshot_during_rebuild(tmp_path, monkeypatch):
    adapter = LlamaIndexRetrievalAdapter(tmp_path / "unused.sqlite3", tokenizer=lambda value: value.split())
    knowledge_id = "K123456789ABC"
    old_records = {
        knowledge_id: {
            "knowledge_id": knowledge_id, "source": "old.txt", "chunk_no": 0,
            "location": "", "text": "old snapshot",
        }
    }

    class MutatingRetriever:
        def retrieve(self, _query):
            adapter._records = {}
            return [SimpleNamespace(score=2.0, node=SimpleNamespace(node_id=knowledge_id))]

    adapter._signature = "stable"
    adapter._retriever = MutatingRetriever()
    adapter._records = old_records
    monkeypatch.setattr(adapter, "_database_signature", lambda: "stable")

    results, rebuilt = adapter._bm25_results(["old"])

    assert rebuilt is False
    assert results[0]["source"] == "old.txt"


def test_zero_bm25_weight_does_not_insert_bm25_only_candidate(tmp_path, monkeypatch):
    adapter = LlamaIndexRetrievalAdapter(tmp_path / "unused.sqlite3", tokenizer=lambda value: value.split())
    adapter.native_weight = 1.0
    adapter.bm25_weight = 0.0
    native = [
        {
            "knowledge_id": f"K{index:012X}", "source": "native.txt", "chunk_no": index,
            "text": f"native {index}", "score": 0.20 - index * 0.01,
        }
        for index in range(1, 6)
    ]
    novel = {
        "knowledge_id": "KFFFFFFFFFFFF", "source": "lexical.txt", "chunk_no": 0,
        "text": "lexical only", "score": 0.99, "bm25_score": 100.0,
        "bm25_rank": 1, "matched_queries": ["lexical"],
        "retrieval_backends": ["llamaindex-bm25"],
    }
    monkeypatch.setattr(adapter, "_bm25_results", lambda _queries: ([novel], False))

    results, _audit = adapter.fuse(
        ["lexical"], native, top_k=4, max_chars=10_000, per_source_limit=8
    )

    assert all(item["knowledge_id"] != "KFFFFFFFFFFFF" for item in results)
    assert results[0]["score"] == results[0]["confidence_score"]
    assert results[0]["score"] == native[0]["score"]
    assert results[0]["fusion_score"] != results[0]["confidence_score"]
