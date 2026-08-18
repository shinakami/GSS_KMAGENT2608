from src.bdbu_agent import web_search


def test_merge_sources_preserves_permanent_ids_and_query_history():
    first = web_search.merge_sources([], [
        {"title": "A", "url": "https://example.com/a?utm_source=x", "snippet": "one", "queries": ["q1"]},
        {"title": "B", "url": "https://example.com/b", "snippet": "two", "queries": ["q1"]},
    ])
    second = web_search.merge_sources(first, [
        {"title": "A2", "url": "https://example.com/a", "snippet": "updated", "queries": ["q2"]},
        {"title": "C", "url": "https://example.com/c", "snippet": "three", "queries": ["q2"]},
    ])

    assert [(item["url"], item["citation_id"]) for item in second] == [
        ("https://example.com/a", 1),
        ("https://example.com/b", 2),
        ("https://example.com/c", 3),
    ]
    assert second[0]["queries"] == ["q1", "q2"]


def test_source_quality_score_is_transparent():
    result = web_search.score_source_quality({
        "title": "Government report",
        "url": "https://data.gov.tw/report/official.pdf",
        "snippet": "正式統計報告",
        "fetch_status": "ok",
        "content_chars": 5000,
    })
    assert result["quality_score"] >= 75
    assert result["quality_label"] == "高"
    assert "已成功讀取全文" in result["quality_reasons"]


def test_validate_citations_checks_each_sentence_and_evidence():
    sources = [{
        "citation_id": 1,
        "title": "BDBU 年度報告",
        "url": "https://example.com/report",
        "snippet": "BDBU 2026 年營收成長 20%",
        "full_text": "BDBU 2026 年營收成長 20%，主要來自新產品。",
    }]
    audit = web_search.validate_citations(
        "BDBU 2026 年營收成長 20%。[S1]\n另一項數據尚未附來源。",
        sources,
    )
    assert audit["checked_sentences"] == 2
    assert audit["supported_sentences"] == 1
    assert audit["uncited_sentences"] == 1


def test_research_plan_uses_multiple_queries_and_keeps_existing_ids(monkeypatch):
    def fake_search(query, _max_results):
        suffix = "a" if query == "市場規模" else "b"
        return [{"title": suffix, "url": f"https://example.com/{suffix}", "snippet": query, "queries": [query]}]

    monkeypatch.setattr(web_search, "search_web", fake_search)
    monkeypatch.setattr(
        web_search,
        "enrich_sources",
        lambda sources, **_kwargs: [web_search.score_source_quality({**source, "fetch_status": "ok", "full_text": source["snippet"] * 100, "content_chars": 2000}) for source in sources],
    )
    existing = [{"citation_id": 7, "title": "old", "url": "https://example.com/old", "snippet": "old"}]
    merged, plan = web_search.research_web(["市場規模", "官方統計"], existing)

    assert plan["queries"] == ["市場規模", "官方統計"]
    assert plan["unique_sources"] == 2
    assert [item["citation_id"] for item in merged] == [7, 8, 9]


def test_private_urls_are_blocked_before_fetch():
    try:
        web_search._assert_public_url("http://127.0.0.1/private")
    except ValueError as exc:
        assert "內部" in str(exc) or "本機" in str(exc)
    else:
        raise AssertionError("private URL was not blocked")


def test_quick_research_keeps_all_sources_but_fetches_only_eight(monkeypatch):
    monkeypatch.setattr(
        web_search,
        "search_web",
        lambda query, _max: [
            {"title": f"來源 {index}", "url": f"https://example.com/{index}", "snippet": query, "queries": [query]}
            for index in range(20)
        ],
    )
    attempted = []

    def fake_enrich(sources, **_kwargs):
        attempted.extend(sources)
        return [{**item, "fetch_status": "ok", "full_text": item["snippet"] * 100, "content_chars": 2000} for item in sources]

    monkeypatch.setattr(web_search, "enrich_sources", fake_enrich)
    sources, plan = web_search.research_web(["台灣出生人數"], mode="quick")

    assert len(sources) == 20
    assert len(attempted) == 8
    assert plan["full_text_attempted"] == 8
    assert plan["metadata_only"] == 12


def test_source_context_respects_total_character_budget():
    sources = [
        {
            "citation_id": index,
            "title": f"來源 {index}",
            "url": f"https://example.com/{index}",
            "snippet": "摘要",
            "full_text": "資料" * 2000,
            "fetch_status": "ok",
            "quality_score": 80,
        }
        for index in range(1, 20)
    ]
    context = web_search.sources_as_context(sources, max_text_per_source=2000, max_total_chars=7000)
    assert len(context) <= 7000
    assert "[S1]" in context
