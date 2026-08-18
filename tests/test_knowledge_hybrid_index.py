import sqlite3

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
