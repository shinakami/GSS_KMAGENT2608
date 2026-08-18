from src.bdbu_agent.source_registry import register_sources


def test_source_ids_are_permanent_within_each_conversation(tmp_path):
    database = tmp_path / "sources.sqlite3"
    first = register_sources(database, "chat-a", [
        {"url": "https://example.com/page?utm_source=test", "title": "First"},
        {"url": "https://example.org/other", "title": "Second"},
    ])
    later = register_sources(database, "chat-a", [
        {"url": "https://example.org/other", "title": "Updated"},
        {"url": "https://example.net/new", "title": "Third"},
    ])
    another_chat = register_sources(database, "chat-b", [
        {"url": "https://example.org/other", "title": "Independent"},
    ])

    assert [item["citation_id"] for item in first] == [1, 2]
    assert [item["citation_id"] for item in later] == [2, 3]
    assert another_chat[0]["citation_id"] == 1
