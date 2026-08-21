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
