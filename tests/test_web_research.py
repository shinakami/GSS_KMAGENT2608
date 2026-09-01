from src.bdbu_agent import web_retrieval, web_search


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


def test_validate_citations_rejects_unsupported_numeric_claim():
    sources = [{
        "citation_id": 1, "title": "BDBU 年度報告",
        "url": "https://example.com/report",
        "full_text": "BDBU 2026 年營收成長 20%。",
    }]

    audit = web_search.validate_citations("BDBU 2026 年營收成長 80%。[S1]", sources)

    assert audit["supported_sentences"] == 0
    assert audit["invalid_sentences"] == 1
    assert "80%" in audit["details"][0]["support"][0]["fact_mismatches"]


def test_validate_citations_accepts_formatted_and_derived_market_numbers():
    sources = [{
        "citation_id": 1,
        "title": "官方指數",
        "url": "https://example.com/index",
        "full_text": (
            "日期=20260831；時間=13:33:00；"
            "昨收指數=46331.45；最新指數=46128.47"
        ),
    }]

    audit = web_search.validate_citations(
        "2026 年 8 月 31 日 13:33，指數由 46,331.45 "
        "降至 46,128.47，下跌 202.98 點。[S1]",
        sources,
        embedding_service=False,
    )

    assert audit["supported_sentences"] == 1
    assert audit["contradicted_sentences"] == 0

    formula_audit = web_search.validate_citations(
        "$46,128.47 - 46,331.45 = -202.98$ [S1]",
        sources,
        embedding_service=False,
    )
    assert formula_audit["supported_sentences"] == 1


def test_validate_citations_checks_chinese_adjacent_sla_and_date_facts():
    sources = [{
        "citation_id": 1,
        "title": "SLA",
        "url": "https://example.com/sla",
        "full_text": "CP4111F03 規定回應低於5秒，日期為2026年12月31日。",
    }]

    audit = web_search.validate_citations(
        "CP4111F03 規定回應低於1秒，日期為2026年12月31日。[S1]",
        sources,
    )

    mismatches = audit["details"][0]["support"][0]["fact_mismatches"]
    assert "1秒" in mismatches
    assert "cp4111f03" not in mismatches


def test_validate_citations_accepts_multiple_sources_in_one_bracket():
    sources = [
        {"citation_id": 1, "title": "A", "url": "https://example.com/a", "full_text": "藥品庫存每日監測。"},
        {"citation_id": 2, "title": "B", "url": "https://example.com/b", "full_text": "異常時發送採購通知。"},
    ]

    audit = web_search.validate_citations(
        "藥品庫存每日監測，異常時發送採購通知。[S1, S2]",
        sources,
    )

    assert audit["details"][0]["citations"] == [1, 2]
    assert audit["invalid_sentences"] == 0


def test_research_plan_uses_multiple_queries_and_keeps_existing_ids(monkeypatch):
    def fake_search(query, _max_results):
        suffix = "a" if query == "市場規模" else "b"
        return [{"title": suffix, "url": f"https://data.gov.tw/{suffix}", "snippet": query, "queries": [query]}]

    monkeypatch.setattr(web_search, "search_web", fake_search)
    monkeypatch.setattr(
        web_search,
        "enrich_sources",
        lambda sources, **_kwargs: [web_search.score_source_quality({**source, "fetch_status": "ok", "full_text": source["snippet"] * 100, "content_chars": 2000}) for source in sources],
    )
    existing = [{"citation_id": 7, "title": "old", "url": "https://data.gov.tw/old", "snippet": "old"}]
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


def test_quick_research_keeps_candidates_in_audit_but_returns_only_adopted_evidence(monkeypatch):
    monkeypatch.setattr(
        web_search,
        "search_web",
        lambda query, _max: [
            {"title": f"來源 {index}", "url": f"https://data.gov.tw/{index}", "snippet": query, "queries": [query]}
            for index in range(20)
        ],
    )
    attempted = []

    def fake_enrich(sources, **_kwargs):
        attempted.extend(sources)
        return [
            {
                **item,
                "fetch_status": "ok",
                "full_text": (item["title"] + " " + item["snippet"]) * 100,
                "content_chars": 2000,
            }
            for item in sources
        ]

    monkeypatch.setattr(web_search, "enrich_sources", fake_enrich)
    sources, plan = web_search.research_web(["台灣出生人數"], mode="quick")

    assert len(sources) == 8
    assert all(item["adoption_status"] == "adopted" for item in sources)
    assert plan["candidate_sources"] == 20
    assert plan["permanent_registry_policy"] == "adopted_evidence_only"
    assert len(attempted) == 8
    assert plan["full_text_attempted"] == 8
    assert plan["metadata_only"] == 12


def test_taiwan_market_query_seeds_first_party_apis():
    queries = web_search.plan_web_queries("請整理今天台股走勢", "quick")

    sources = web_search._official_market_sources(queries)

    assert [item["url"] for item in sources] == [
        "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch=tse_t00.tw%7Cotc_o00.tw&json=1&delay=0",
        "https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK",
        "https://www.tpex.org.tw/openapi/v1/tpex_index",
    ]
    assert all(item["official_api"] for item in sources)


def test_mixed_us_and_taiwan_market_query_is_balanced_and_uses_two_dates():
    queries = web_search.plan_web_queries("請總結昨日美股跟今日台股", "deep")

    assert len(queries) == 6
    assert sum("美股" in query or "S&P 500" in query for query in queries) >= 3
    assert sum("台股" in query for query in queries) >= 2
    dates = {
        value
        for query in queries
        for value in __import__("re").findall(r"20\d{2}-\d{2}-\d{2}", query)
    }
    assert len(dates) == 2


def test_temporal_filter_uses_each_sources_discovery_query_date():
    values = web_search._apply_temporal_eligibility([
        {
            "title": "US close",
            "url": "https://example.com/us",
            "queries": ["2026-08-31 美股 S&P 500 close"],
            "full_text": "2026-08-31 S&P 500 market close data",
        },
        {
            "title": "Taiwan intraday",
            "url": "https://example.com/tw",
            "queries": ["2026-09-01 台股 加權指數"],
            "full_text": "2026-09-01 台股加權指數盤中資料",
        },
    ], ["2026-08-31 美股", "2026-09-01 台股"])

    assert [item["temporal_status"] for item in values] == ["exact_date", "exact_date"]


def test_market_coverage_keeps_requested_markets_independent():
    coverage = web_search.market_source_coverage(
        "昨日美股跟今日台股",
        [{"title": "臺灣證券交易所", "url": "https://www.twse.com.tw/", "full_text": "台股加權指數"}],
    )

    assert coverage["covered"] == ["tw_market"]
    assert coverage["missing"] == ["us_market"]
    assert coverage["complete"] is False


def test_wrong_date_market_article_is_ineligible_but_official_latest_is_kept():
    queries = ["今天台股走勢 2026-08-31"]
    values = web_search._apply_temporal_eligibility([
        {
            "title": "8月26日台股大漲",
            "url": "https://example.com/old-news",
            "full_text": "2026-08-26 台股上漲 600 點。",
        },
        {
            "title": "臺灣證券交易所官方資料",
            "url": "https://openapi.twse.com.tw/v1/exchangeReport/FMTQIK",
            "full_text": "最新可得交易日資料。",
            "official_api": True,
        },
    ], queries)

    assert values[0]["temporal_status"] == "rejected_wrong_or_unknown_date"
    assert values[0]["eligibility_rejection"]
    assert values[1]["temporal_status"] == "official_latest_available"
    assert "eligibility_rejection" not in values[1]


def test_json_api_payload_becomes_readable_evidence():
    text, metadata = web_search._extract_json(
        b'[{"Date":"20260831","TAIEX":"46128.47","Change":"-202.98"}]',
        "utf-8",
    )

    assert "日期=20260831" in text
    assert "發行量加權股價指數=46128.47" in text
    assert metadata["record_count"] == 1


def test_dated_json_records_are_presented_newest_first():
    text, _metadata = web_search._extract_json(
        b'[{"Date":"20260828"},{"Date":"20260829"},{"Date":"20260831"}]',
        "utf-8",
    )

    assert text.splitlines()[0].endswith("日期=20260831")


def test_search_uses_supported_safe_mode_and_discards_unsafe_noise(monkeypatch):
    calls = []

    class FakeSearch:
        def __init__(self, **_kwargs):
            pass

        def text(self, query, **kwargs):
            calls.append(kwargs)
            return [
                {"title": "台股市場官方資料", "href": "https://data.gov.tw/market", "body": "台股市場指數"},
                {"title": "禁漫天堂", "href": "https://unsafe.invalid/", "body": "H動漫"},
            ]

    monkeypatch.setattr(web_search, "DDGS", FakeSearch)

    values = web_search.search_web("台股市場")

    assert calls[0]["safesearch"] == "on"
    assert [item["url"] for item in values] == ["https://data.gov.tw/market"]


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


def test_invalid_registered_source_is_not_exposed_as_snone():
    invalid = [{
        "citation_id": None, "citation_error": "invalid_source_url",
        "title": "bad", "url": "", "snippet": "private",
    }]

    assert web_search.sources_as_context(invalid) == ""
    audit = web_search.validate_citations("可驗證的敘述。[S1]", invalid)
    assert audit["invalid_sentences"] == 1


def test_full_web_text_is_split_into_stable_bounded_chunks():
    chunks = web_retrieval.segment_web_source({
        "citation_id": 4,
        "title": "長篇報告",
        "url": "https://example.com/report",
        "full_text": ("第一段說明。" * 180) + "\n" + ("第二段說明。" * 180),
    })

    assert len(chunks) > 1
    assert chunks[0]["chunk_id"] == "S4-C1"
    assert all(len(item["text"]) <= 1600 for item in chunks)


def test_bm25_selects_relevant_web_paragraph_without_embedding(monkeypatch):
    monkeypatch.setattr(web_retrieval, "_configured_embedding_service", lambda: None)
    sources = [{
        "citation_id": 1,
        "title": "系統規格",
        "url": "https://example.com/spec",
        "full_text": ("一般背景資料。" * 250) + "\nCP4111F03 規定回應時間必須低於 5 秒。",
        "fetch_status": "ok",
        "quality_score": 80,
        "quality_label": "高",
        "search_rank": 1,
    }]

    ranked, audit = web_retrieval.rank_web_evidence(sources, ["CP4111F03 回應時間"])

    assert audit["embedding_status"] == "disabled"
    assert audit["bm25_candidates"] > 0
    assert ranked[0]["adoption_status"] == "adopted"
    assert any("CP4111F03" in item["text"] for item in ranked[0]["evidence_chunks"])


def test_embedding_and_bm25_are_combined_by_rrf():
    class FakeEmbeddingService:
        def embed_many(self, texts, *, input_kind, cancelled):
            if input_kind == "query":
                return [[1.0, 0.0]], {"kind": "query"}
            vectors = [
                [1.0, 0.0] if "semantic-target" in text else [0.0, 1.0]
                for text in texts
            ]
            return vectors, {"kind": "text"}

    sources = [{
        "citation_id": 1,
        "title": "融合測試",
        "url": "https://example.com/fusion",
        "full_text": "精確關鍵字 BM25 排序段落。\n" + ("間隔文字。" * 220) + "\nsemantic-target 語意相關段落。",
        "fetch_status": "ok",
        "quality_score": 90,
        "search_rank": 1,
    }]

    ranked, audit = web_retrieval.rank_web_evidence(
        sources,
        ["精確關鍵字 BM25"],
        embedding_service=FakeEmbeddingService(),
    )

    assert audit["embedding_status"] == "ready"
    assert audit["weights"]["bm25"] > 0
    assert audit["weights"]["embedding"] > 0
    assert all("fusion_score" in item for item in ranked[0]["evidence_chunks"])


def test_quality_gate_excludes_source_from_context_and_citation_acceptance():
    source = {
        "citation_id": 1,
        "title": "低品質來源",
        "url": "http://example.com/post",
        "full_text": "BDBU 2026 年營收成長 20%。",
        "fetch_status": "ok",
        "quality_score": 20,
        "adoption_status": "review_only",
        "evidence_chunks": [{"chunk_id": "S1-C1", "text": "BDBU 2026 年營收成長 20%。"}],
    }

    assert web_search.sources_as_context([source]) == ""
    audit = web_search.validate_citations("BDBU 2026 年營收成長 20%。[S1]", [source])
    assert audit["supported_sentences"] == 0
    assert audit["quality_rejected_citations"] == 1
