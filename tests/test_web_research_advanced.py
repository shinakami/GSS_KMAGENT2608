from io import BytesIO

from reportlab.pdfgen.canvas import Canvas

from src.bdbu_agent import web_search
from src.bdbu_agent.web_evidence_index import WebEvidenceIndex
from src.bdbu_agent.web_retrieval import rank_web_evidence


class _Response:
    is_redirect = False
    is_permanent_redirect = False
    encoding = "utf-8"
    headers = {"content-type": "text/html; charset=utf-8"}

    def __init__(self, data: bytes):
        self.data = data

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size=65536):
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start:start + chunk_size]


def test_fetch_source_preserves_text_beyond_legacy_16000_limit(monkeypatch):
    marker = "FULL-TEXT-END-MARKER"
    html = ("<html><main>" + ("長篇內容。" * 4000) + marker + "</main></html>").encode()
    monkeypatch.setattr(web_search, "_assert_public_url", lambda _url: None)
    monkeypatch.setattr(web_search.requests.Session, "get", lambda *_args, **_kwargs: _Response(html))

    result = web_search.fetch_source({
        "url": "https://example.com/long", "title": "long", "snippet": "long"
    })

    assert marker in result["full_text"]
    assert len(result["full_text"]) > 16000
    assert result["content_chars"] == len(result["full_text"])


def test_html_metadata_and_tables_are_preserved():
    html = b"""<html><head>
    <meta name="author" content="BDBU">
    <meta property="article:published_time" content="2026-08-01T00:00:00+08:00">
    </head><body><main><p>Report body</p>
    <table><tr><th>GPU</th><th>Memory</th></tr><tr><td>A40</td><td>48GB</td></tr></table>
    </main></body></html>"""

    _title, text, metadata = web_search._extract_html(html, "utf-8")

    assert "GPU\tMemory" in text
    assert "A40\t48GB" in text
    assert metadata["author"] == "BDBU"
    assert metadata["table_count"] == 1


def test_scanned_pdf_uses_existing_ocr_toolchain(monkeypatch):
    output = BytesIO()
    canvas = Canvas(output)
    canvas.showPage()
    canvas.save()
    from src.bdbu_agent import document_loader
    monkeypatch.setattr(document_loader, "pdf_ocr_available", lambda: True)
    monkeypatch.setattr(document_loader, "_ocr_pdf", lambda _data, _count, _pages: ["掃描頁 OCR 內容"])

    text, metadata = web_search._extract_pdf(output.getvalue())

    assert "掃描頁 OCR 內容" in text
    assert metadata["ocr_pages"] == 1


def test_query_planner_expands_ordinary_quick_chat():
    queries = web_search.plan_web_queries("NVIDIA A40 的官方規格是什麼？", "quick")

    assert len(queries) == 3
    assert queries[0].startswith("NVIDIA A40")
    assert any("官方" in item for item in queries)


def test_query_planner_anchors_relative_stock_query_to_date_and_market():
    queries = web_search.plan_web_queries("請幫我總結一下今天股市", "quick")

    assert len(queries) == 3
    assert all("20" in item for item in queries)
    assert any("台灣股市" in item and "官方" in item for item in queries)
    assert any("全球主要股市" in item for item in queries)


def test_deep_stock_query_adds_drivers_breadth_and_risk_facets():
    queries = web_search.plan_web_queries("請總結今日台股", "deep")

    assert len(queries) == 6
    assert any("成交量" in item and "法人買賣超" in item for item in queries)
    assert any("盤勢" in item and "原因" in item for item in queries)
    assert any("風險" in item and "後續觀察" in item for item in queries)


def test_quality_score_exposes_five_dimensions():
    result = web_search.score_source_quality({
        "title": "Official", "snippet": "report", "url": "https://data.gov.tw/report.pdf",
        "fetch_status": "ok", "content_chars": 5000, "published_at": "2026-01-01",
    })

    assert set(result["quality_dimensions"]) == {
        "authority", "freshness", "originality", "content", "corroboration"
    }
    assert result["quality_dimensions"]["authority"] >= 90


def test_semantic_zero_score_is_not_adopted(tmp_path):
    class ZeroEmbedding:
        def embed_many(self, texts, *, input_kind, cancelled):
            vector = [1.0, 0.0] if input_kind == "query" else [0.0, 1.0]
            return [vector for _ in texts], {}

    sources = [{
        "citation_id": 1, "title": "unrelated", "url": "https://example.com/unrelated",
        "full_text": "這是完全無關的飲食文章。" * 100,
        "fetch_status": "ok", "quality_score": 90, "search_rank": 1,
    }]
    ranked, _audit = rank_web_evidence(
        sources,
        ["CP4111F03 系統回應時間"],
        embedding_service=ZeroEmbedding(),
        evidence_index=WebEvidenceIndex(tmp_path / "index.sqlite3"),
    )

    assert ranked[0]["evidence_chunks"] == []
    assert ranked[0]["adoption_status"] == "rejected"


def test_persistent_paragraph_index_reuses_complete_page(tmp_path):
    index = WebEvidenceIndex(tmp_path / "index.sqlite3")
    source = {
        "citation_id": 1, "title": "spec", "url": "https://example.com/spec",
        "full_text": "CP4111F03 規定系統回應時間低於 5 秒。" * 100,
        "fetch_status": "ok", "quality_score": 90, "search_rank": 1,
    }
    first, first_audit = rank_web_evidence(
        [source], ["CP4111F03 5 秒"], embedding_service=False, evidence_index=index
    )
    second, second_audit = rank_web_evidence(
        [source], ["CP4111F03 5 秒"], embedding_service=False, evidence_index=index
    )

    assert first[0]["evidence_chunks"][0]["text"] == second[0]["evidence_chunks"][0]["text"]
    assert first_audit["paragraph_index"]["pages"] == 1
    assert second_audit["paragraph_index"]["pages"] == 1
    assert first_audit["paragraph_index_cache_hits"] == 0
    assert second_audit["paragraph_index_cache_hits"] == 1


def test_citation_entailment_rejects_negation_conflict():
    sources = [{
        "citation_id": 1, "title": "spec", "url": "https://example.com/spec",
        "full_text": "系統支援自動警示。", "adoption_status": "adopted",
        "evidence_chunks": [{"text": "系統支援自動警示。"}],
    }]

    audit = web_search.validate_citations("系統不支援自動警示。[S1]", sources, embedding_service=False)

    assert audit["supported_sentences"] == 0
    assert audit["contradicted_sentences"] == 1
    assert audit["details"][0]["support"][0]["relation"] == "contradiction"


def test_unrelated_page_disclaimer_does_not_create_negation_conflict():
    sources = [{
        "citation_id": 1,
        "title": "市場資料",
        "url": "https://example.com/stock",
        "full_text": (
            "中性資訊，不構成投資建議。\n"
            "2330 台積電 收盤 2420 上漲 10 漲幅 0.41%。"
        ),
    }]

    audit = web_search.validate_citations(
        "台積電（2330）收盤 2420 元，上漲 0.41%。[S1]",
        sources,
        embedding_service=False,
    )

    assert audit["supported_sentences"] == 1
    assert audit["contradicted_sentences"] == 0


def test_citation_entailment_accepts_auditable_relative_percentage():
    sources = [{
        "citation_id": 1,
        "title": "官方即時指數",
        "url": "https://example.com/index",
        "full_text": "最新指數為 46128.47，昨日收盤為 46331.45。",
    }]

    audit = web_search.validate_citations(
        "指數較昨日收盤下跌 202.98 點，跌幅約 0.44%。[S1]",
        sources,
        embedding_service=False,
    )

    assert audit["supported_sentences"] == 1
    assert audit["details"][0]["combined_support"]["fact_mismatches"] == []


def test_citation_entailment_rejects_unrelated_percentage_inference():
    sources = [{
        "citation_id": 1,
        "title": "官方即時指數",
        "url": "https://example.com/index",
        "full_text": "最新指數為 46128.47，昨日收盤為 46331.45。",
    }]

    audit = web_search.validate_citations(
        "指數較昨日收盤下跌 202.98 點，跌幅約 9.99%。[S1]",
        sources,
        embedding_service=False,
    )

    assert audit["supported_sentences"] == 0
    assert "9.99%" in audit["details"][0]["combined_support"]["fact_mismatches"]


def test_conflict_detector_reports_cross_source_fact_disagreement():
    sources = [
        {
            "citation_id": 1, "adoption_status": "adopted",
            "evidence_chunks": [{"chunk_id": "S1-C1", "text": "A40 GPU 顯存容量為 48GB。"}],
        },
        {
            "citation_id": 2, "adoption_status": "adopted",
            "evidence_chunks": [{"chunk_id": "S2-C1", "text": "A40 GPU 顯存容量為 80GB。"}],
        },
    ]

    conflicts = web_search.detect_source_conflicts(sources)

    assert conflicts
    assert conflicts[0]["reason"] == "fact_mismatch"


def test_prune_invalid_cited_claim_line():
    text = "可保留的說明。\nA40 具備 80GB 顯存。[S1]"
    audit = {
        "details": [{
            "sentence": "A40 具備 80GB 顯存。[S1]", "status": "invalid", "citations": [1]
        }]
    }

    result, removed = web_search.prune_unsupported_claims(text, audit)

    assert result == "可保留的說明。"
    assert removed


def test_prune_removes_orphan_table_and_dangling_labels():
    text = """台股指數低於昨日收盤 [S1]。

### 詳細行情
| 指數 | 漲跌 |
| :--- | :--- |
| 加權 | 下跌 100 點 |
### 個股表現
* **下跌個股**："""
    audit = {
        "details": [{
            "sentence": "| 指數 | 漲跌 |", "status": "invalid", "citations": []
        }, {
            "sentence": "| 加權 | 下跌 100 點 |", "status": "invalid", "citations": []
        }]
    }

    result, removed = web_search.prune_unsupported_claims(text, audit)

    assert result == "台股指數低於昨日收盤 [S1]。"
    assert len(removed) == 2


def test_prune_invalid_sentence_preserves_supported_sentence_on_same_line():
    text = "A40 顯存為 48GB。[S1] A40 顯存為 80GB。[S1]"
    audit = web_search.validate_citations(
        text,
        [{
            "citation_id": 1,
            "title": "A40",
            "url": "https://example.com/a40",
            "full_text": "A40 GPU 顯存容量為 48GB。",
        }],
        embedding_service=False,
    )

    result, removed = web_search.prune_unsupported_claims(text, audit)

    assert "48GB" in result
    assert "80GB" not in result
    assert removed


def test_citation_validation_ignores_markdown_headings_and_prunes_uncited_claims():
    text = "### 市場表現\n台股上漲 500 點。\n### 後續觀察"
    audit = web_search.validate_citations(text, [], embedding_service=False)

    assert audit["checked_sentences"] == 1
    result, removed = web_search.prune_unsupported_claims(text, audit)
    assert "台股上漲" not in result
    assert removed


def test_citation_validation_ignores_bold_numbered_section_labels():
    text = "**1. 發行量加權股價指數表現：**\n指數為 100 點。[S1]"
    sources = [{
        "citation_id": 1,
        "title": "指數",
        "url": "https://example.com/index",
        "full_text": "發行量加權股價指數為 100 點。",
    }]

    audit = web_search.validate_citations(text, sources, embedding_service=False)

    assert audit["checked_sentences"] == 1
    assert audit["supported_sentences"] == 1


def test_heading_citation_is_safely_inherited_by_table_rows_and_bullets():
    text = """#### 市場指數 [S1]
| 名稱 | 最新值 |
| :--- | :--- |
| 加權指數 | 46128.47 |
* 昨日收盤為 46331.45。"""
    sources = [{
        "citation_id": 1,
        "title": "官方市場資料",
        "url": "https://example.com/index",
        "full_text": "加權指數最新值 46128.47，昨日收盤為 46331.45。",
    }]

    normalized, inherited = web_search.inherit_scoped_citations(text)
    audit = web_search.validate_citations(normalized, sources, embedding_service=False)

    assert inherited == 2
    assert "| 加權指數 | 46128.47 [S1] |" in normalized
    assert "昨日收盤為 46331.45 [S1]。" in normalized
    assert audit["checked_sentences"] == 2
    assert audit["supported_sentences"] == 2


def test_citation_on_list_parent_is_inherited_only_by_nested_children():
    text = """### 關鍵證據
* **指數表現（截至 13:33）** [S2]：
    * 加權指數為 46948.72 點。
    * 昨收為 46128.47 點。
* **其他主題**：
    * 這個句子不得繼承 S2。"""

    normalized, inherited = web_search.inherit_scoped_citations(text)

    assert "46948.72 點 [S2]。" in normalized
    assert "46128.47 點 [S2]。" in normalized
    assert "這個句子不得繼承 S2。 [S2]" not in normalized
    assert inherited == 2


def test_empty_web_outline_gets_honest_insufficient_evidence_answer():
    assert web_search.answer_has_substantive_web_content(
        "### 市場表現\n### 產業焦點\n**注意事項：** 請以官方資訊為準。"
    ) is False

    answer = web_search.insufficient_evidence_answer(
        "請幫我總結一下今天股市",
        [{
            "citation_id": 3,
            "title": "臺灣證券交易所市場資訊",
            "url": "https://example.com/market",
            "adoption_status": "adopted",
        }],
    )

    assert "公開資料不足" in answer
    assert "台股、美股、日股或全球市場" in answer
    assert "[S3]" not in answer
