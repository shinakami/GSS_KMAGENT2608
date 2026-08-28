from src.bdbu_agent.knowledge_retrieval import (
    build_chapter_queries,
    chapter_top_k,
    retrieve_chapter_knowledge,
    retrieve_chapters_knowledge_batch,
)


def test_chapter_queries_use_section_tables_fields_and_synonyms():
    section = {
        "section_id": "security",
        "title": "系統安全設計",
        "tables": [{
            "table_id": "access",
            "title": "權限矩陣",
            "fields": [{"field_id": "role", "title": "角色權限"}],
        }],
    }

    queries = build_chapter_queries("建立完整規格書", section)

    assert queries[0] == "系統安全設計"
    assert any("權限矩陣" in item for item in queries)
    assert any("資安" in item and "加密" in item for item in queries)
    assert chapter_top_k(8, section) > 8


def test_low_confidence_retrieval_broadens_query_and_keeps_audit():
    calls = []

    def fake_search(queries, **kwargs):
        calls.append((queries, kwargs))
        if len(calls) == 1:
            return []
        return [{
            "knowledge_id": "K123456789ABC",
            "source": "security.docx",
            "chunk_no": 0,
            "text": "系統安全設計包含身分驗證、角色權限、加密與稽核紀錄。",
            "score": 0.45,
        }]

    pack = retrieve_chapter_knowledge(
        fake_search,
        "依知識庫建立規格書",
        {"section_id": "security", "title": "系統安全設計", "tables": []},
        base_top_k=8,
    )

    assert len(calls) == 2
    assert pack["audit"]["fallback_used"] is True
    assert pack["audit"]["status"] == "ready"
    assert pack["audit"]["sources"] == ["security.docx"]


def test_batch_chapter_retrieval_uses_one_initial_and_one_low_confidence_phase():
    calls = []
    reranked = []
    ready_chunk = {
        "knowledge_id": "K111111111111",
        "source": "architecture.docx",
        "chunk_no": 0,
        "text": "系統架構包含元件、模組與部署拓樸。",
        "score": 0.5,
    }
    fallback_chunks = [
        {
            "knowledge_id": f"K{index:012X}",
            "source": "security.docx",
            "chunk_no": index,
            "text": f"系統安全設計包含驗證、權限與稽核 {index}。",
            "score": 0.4 - index * 0.01,
        }
        for index in range(1, 6)
    ]

    def fake_batch(requests):
        calls.append(requests)
        if len(calls) == 1:
            return [[ready_chunk], []]
        return [fallback_chunks]

    def reranker(query, candidates, limit):
        reranked.append((query, len(candidates), limit))
        return list(reversed(candidates))[:limit]

    sections = [
        {"section_id": "architecture", "title": "系統架構", "tables": []},
        {"section_id": "security", "title": "系統安全設計", "tables": []},
    ]
    packs = retrieve_chapters_knowledge_batch(
        fake_batch,
        "依知識庫建立規格書",
        sections,
        base_top_k=8,
        reranker=reranker,
    )

    assert len(calls) == 2
    assert len(calls[0]) == 2
    assert len(calls[1]) == 1
    assert packs[0]["audit"]["fallback_used"] is False
    assert packs[1]["audit"]["fallback_used"] is True
    assert packs[1]["audit"]["status"] == "ready"
    assert reranked == [("系統安全設計", 5, 8)]
    assert packs[1]["chunks"][0]["knowledge_id"] == "K000000000005"
