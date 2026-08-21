from src.bdbu_agent.knowledge_retrieval import (
    build_chapter_queries,
    chapter_top_k,
    retrieve_chapter_knowledge,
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
