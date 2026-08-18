from src.bdbu_agent.knowledge_index import KnowledgeIndex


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
