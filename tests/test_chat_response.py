from io import BytesIO
from types import SimpleNamespace
import threading
import time

from docx import Document

from src.bdbu_agent import chat_response
import json
import pytest
import re
import sqlite3


def test_completion_open_deadline_includes_synchronous_stream_setup():
    closed = threading.Event()

    class LateStream:
        def close(self):
            closed.set()

    def slow_open():
        time.sleep(0.08)
        return LateStream()

    with pytest.raises(TimeoutError, match="first text deadline"):
        chat_response._call_with_deadline(
            slow_open,
            timeout=0.02,
            cancelled=lambda: False,
            timeout_message="first text deadline",
        )

    assert closed.wait(0.5)


def test_completion_open_deadline_returns_ready_stream():
    stream = object()
    assert chat_response._call_with_deadline(
        lambda: stream,
        timeout=0.2,
        cancelled=lambda: False,
        timeout_message="too slow",
    ) is stream


def test_completion_open_deadline_excludes_local_queue_wait():
    started = time.monotonic()
    stream = object()

    def queued_open():
        time.sleep(0.08)
        return stream

    assert chat_response._call_with_deadline(
        queued_open,
        timeout=0.03,
        cancelled=lambda: False,
        timeout_message="model setup timed out",
        excluded_elapsed=lambda: min(0.07, time.monotonic() - started),
    ) is stream


def test_document_batch_limits_expand_only_for_high_context(monkeypatch):
    monkeypatch.delenv("BDBU_DOCUMENT_MAX_BATCH_SECTIONS", raising=False)
    monkeypatch.delenv("BDBU_DOCUMENT_BATCH_COMPLEXITY", raising=False)

    assert chat_response._document_batch_limits(12_000, "完整內容優先") == (4, 10)
    assert chat_response._document_batch_limits(60_000, "完整內容優先") == (6, 18)
    assert chat_response._document_batch_limits(60_000, "嚴格版面") == (2, 7)


def test_document_batch_limits_allow_bounded_operator_override(monkeypatch):
    monkeypatch.setenv("BDBU_DOCUMENT_MAX_BATCH_SECTIONS", "99")
    monkeypatch.setenv("BDBU_DOCUMENT_BATCH_COMPLEXITY", "2")

    assert chat_response._document_batch_limits(60_000, "完整內容優先") == (10, 4)


def test_document_layout_budget_preserves_facts_and_tightens_table_sections():
    prose = chat_response._document_section_layout_budget(
        {"section_id": "overview", "tables": []}, "完整內容優先"
    )
    table = chat_response._document_section_layout_budget(
        {
            "section_id": "requirements",
            "tables": [{"table_id": "t1", "writable": True, "fields": [{"field_id": "id"}]}],
        },
        "版面優先",
    )

    assert prose == {
        "max_consecutive_text_blocks": 2,
        "target_body_characters": 900,
        "preserve_required_facts": True,
    }
    assert table["target_body_characters"] == 520
    assert table["preserve_required_facts"] is True


def test_knowledge_ids_are_immutable_across_structure_model_placeholders():
    protected, mapping = chat_response._protect_knowledge_ids(
        "第一項 [K31BDB2C0C123]，第二項 K2C6F6220C5A9。"
    )

    assert "K31BDB2C0C123" not in protected
    assert "[[BDBU_REF_0001]]" in protected
    assert chat_response._restore_knowledge_ids(
        protected.replace("[[BDBU_REF_0002]]", "BDBU-REF-0002"), mapping
    ) == "第一項 [K31BDB2C0C123]，第二項 [K2C6F6220C5A9]。"


def test_section_tables_excludes_compiled_non_writable_template_chrome():
    section = {"tables": [
        {"table_id": "cover", "writable": False, "fields": []},
        {"table_id": "requirements", "writable": True, "fields": [{"field_id": "id"}]},
    ]}

    assert [item["table_id"] for item in chat_response._section_tables(section)] == ["requirements"]


def test_local_citation_repair_cannot_rewrite_unlisted_content():
    original = "已驗證句子 [S1]。\n待修正句子。"
    output = '''{"repairs":[
      {"original":"待修正句子。","replacement":"待修正句子 [S2]。"},
      {"original":"已驗證句子 [S1]。","replacement":"被篡改。"}
    ]}'''

    repaired, count = chat_response._apply_local_citation_repairs(
        original, output, ["待修正句子。"]
    )

    assert count == 1
    assert repaired == "已驗證句子 [S1]。\n待修正句子 [S2]。"


def test_large_citation_prune_is_disclosed_without_restoring_contradiction():
    delivered = "### 已驗證結論\n台股盤中上漲 [S1]。"
    original = delivered + "\n" + ("原始分析內容" * 80)
    citation_audit = {
        "supported_sentences": 1,
        "repair": {
            "removed_claims": ["資金正在擴散。", "今日上漲 9999 點。"],
            "post_citation_removed_claims": ["後續需觀察成交量。"],
            "contradicted_claims": ["今日上漲 9999 點。[S1]"],
        },
    }

    result, audit = chat_response._preserve_large_citation_prune(
        delivered, original, citation_audit, minimum_retention=0.8
    )

    assert "### 待驗證的初稿內容" in result
    assert "資金正在擴散" in result
    assert "後續需觀察成交量" in result
    assert "9999" not in result
    assert audit["status"] == "partially_verified_with_disclosure"
    assert audit["unverified_claims_preserved"] == 2


def test_chapter_output_filters_nested_files_and_unrequested_sections():
    polluted = """<<<FILE:wrong.pdf>>>
[[SECTION:other]]
must not leak
[[SECTION:target]] Target title
kept body
<<<END_FILE>>>
[[SECTION:second]]
second body
"""

    result = chat_response._sanitize_chapter_output(polluted, ["target", "second"])

    assert result == (
        "[[SECTION:target]]\nkept body\n\n"
        "[[SECTION:second]]\nsecond body"
    )
    assert "FILE" not in result
    assert "must not leak" not in result


def test_plain_single_section_output_is_bound_by_application():
    result = chat_response._bind_single_section_output(
        "# 功能規格\n這是模型正文，但沒有協定標記。", "functional"
    )
    assert result.startswith("[[SECTION:functional]]\n")
    assert "這是模型正文" in result


def test_pdf_conversion_constraint_reaches_artifact_request_and_delivery_audit(monkeypatch):
    constraints = [{
        "source_name": "source.pdf",
        "capability": "content_rebuild_only",
        "preserve_layout_requested": True,
    }]
    requests = []

    def fake_completion(_client, _reasoning, **_kwargs):
        content = "<<<FILE:converted.docx>>>\n重建內容\n<<<END_FILE>>>"
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            requests.append(request)
            return {
                "data": b"candidate", "name": "converted_候選.docx",
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "candidate_only": True,
                "capability_constraints": request.capability_constraints,
                "warnings": [{"code": "pdf_content_rebuild_only", "severity": "blocking"}],
                "qa_levels": {"status": "blocked"},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)
    request_text = (
        "請轉成 Word\n<artifact_capability_constraints>[]</artifact_capability_constraints>\n"
        "<artifact_capability_constraints>"
        + json.dumps(constraints, ensure_ascii=False)
        + "</artifact_capability_constraints>"
    )

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": request_text}],
        temperature=0.2, prompt="請將 PDF 轉成 Word 並保持排版相同",
        should_build_file=True, format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert requests[0].capability_constraints == constraints
    assert "本次交付不可宣稱同版" in result["content"]
    audit = result["artifacts"][0]["template_audit"]
    assert audit["candidate_only"] is True
    assert audit["qa_levels"]["status"] == "blocked"
    assert audit["warnings"][0]["code"] == "pdf_content_rebuild_only"


def test_explicit_model_file_block_is_materialized_when_fast_router_missed(monkeypatch):
    requests = []

    def fake_completion(_client, _reasoning, **_kwargs):
        content = (
            "<<<FILE:需求與計畫統整摘要.pdf>>>\n"
            "# 需求與計畫統整摘要\n完整內容\n"
            "<<<END_FILE>>>"
        )
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])
        ])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            requests.append(request)
            return {
                "data": b"%PDF-test",
                "name": request.name,
                "mime": "application/pdf",
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "整理資料並交付"}],
        temperature=0.2, prompt="整理資料並交付",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
        task_route={"task_type": "knowledge_answer", "label": "知識庫問答", "use_web": False},
    )

    assert len(requests) == 1
    assert requests[0].format_label == "PDF 文件 (.pdf)"
    assert result["artifacts"][0]["name"] == "需求與計畫統整摘要.pdf"
    assert "<<<FILE:" not in result["content"]


def test_length_finish_reason_automatically_continues_plain_answer(monkeypatch):
    streams = iter([
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="第一段未完"), finish_reason="length"
        )])]),
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="，接續完成。"), finish_reason="stop"
        )])]),
    ])
    calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        calls.append(kwargs["messages"])
        return next(streams)

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "請完整回答"}],
        temperature=0.2, prompt="請完整回答",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert result["content"] == "第一段未完，接續完成。"
    assert result["generation_audit"]["continuations"] == 1
    assert result["generation_audit"]["finish_reasons"] == ["length", "stop"]
    assert calls[1][-1]["role"] == "user"


def test_stop_finish_reason_with_incomplete_structure_automatically_continues(monkeypatch):
    streams = iter([
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="### 個股表現\n* **下跌個股**："),
            finish_reason="stop",
        )])]),
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="南亞下跌 3.08%。\n\n### 結論\n市場短線承壓。"),
            finish_reason="stop",
        )])]),
    ])
    calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        calls.append(kwargs["messages"])
        return next(streams)

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "請完整分析市場"}],
        temperature=0.2, prompt="請完整分析市場",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert "南亞下跌 3.08%" in result["content"]
    assert result["content"].endswith("市場短線承壓。")
    assert result["generation_audit"]["finish_reasons"] == ["stop", "stop"]
    assert result["generation_audit"]["continuation_causes"] == ["semantic_incomplete"]
    assert result["generation_audit"]["complete"] is True
    assert len(calls) == 2


def test_complete_web_answer_expands_when_depth_contract_is_missing(monkeypatch):
    short_answer = "### 關鍵證據\n市場指數下跌 [S1]。"
    expanded_answer = """### 結論
市場短線承壓 [S1]。
### 關鍵證據
指數下跌 [S1]。成交量增加 [S1]。外資賣超 [S1]。科技股走弱 [S1]。
### 分析與推論
這表示賣壓並非單一個股現象 [S1]。因此短線波動風險提高 [S1]。
### 限制與後續觀察
仍需觀察後續國際市場與匯率變化 [S1]。"""
    streams = iter([
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=short_answer), finish_reason="stop",
        )])]),
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=expanded_answer), finish_reason="stop",
        )])]),
    ])
    calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        calls.append(kwargs["messages"])
        return next(streams)

    def fake_validate(text, _sources, **_kwargs):
        count = text.count("[S1]")
        return {
            "checked_sentences": count,
            "supported_sentences": count,
            "uncited_sentences": 0,
            "invalid_sentences": 0,
            "quality_rejected_citations": 0,
            "contradicted_sentences": 0,
            "semantic_entailment_status": "disabled",
            "semantic_entailment_error": "",
            "details": [],
        }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(
        chat_response,
        "research_web",
        lambda *_args, **_kwargs: ([{
            "citation_id": 1,
            "title": "市場資料",
            "url": "https://example.com/market",
            "full_text": "市場資料",
            "adoption_status": "adopted",
        }], {"mode": "deep", "queries": ["市場"]}),
    )
    monkeypatch.setattr(chat_response, "validate_citations", fake_validate)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="高",
        request_messages=[{"role": "user", "content": "請總結今日市場"}],
        temperature=0.2, prompt="請總結今日市場",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
        web_tool_enabled=True, response_speed="完整",
        task_route={
            "task_type": "deep_research", "web_mode": "deep",
            "depth_contract": True,
        },
    )

    assert result["content"].startswith(short_answer)
    assert "### 補充分析" in result["content"]
    assert expanded_answer in result["content"]
    assert result["response_depth_audit"]["complete"] is True
    assert [item["phase"] for item in result["response_depth_audit"]["attempts"]] == [
        "initial", "expanded", "combined",
    ]
    assert len(calls) == 2


def test_complete_web_answer_repairs_depth_again_after_citation_pruning(monkeypatch):
    monkeypatch.setenv("BDBU_QA_CONTENT_POLICY", "repair")
    initial = """### 結論
市場短線整體表現偏強 [S1]。
### 關鍵證據
發行量加權指數明顯上漲 [S1]。全市場成交量較前期增加 [S1]。主要電子類股同步走強 [S1]。外資出現明顯買超 [S1]。
### 分析與推論
上述資料顯示市場買盤增強 [S1]。因此第二推論待刪 [S1]。
### 限制與後續觀察
仍需觀察收盤結果 [S1]。"""
    citation_repair = """### 結論
市場短線整體表現偏強 [S1]。
### 關鍵證據
發行量加權指數明顯上漲 [S1]。全市場成交量較前期增加 [S1]。主要電子類股同步走強 [S1]。外資出現明顯買超 [S1]。
### 分析與推論
上述資料顯示市場買盤增強 [S1]。
### 限制與後續觀察
仍需觀察收盤結果 [S1]。"""
    final_repair = """### 結論
市場短線整體表現偏強 [S1]。
### 關鍵證據
發行量加權指數明顯上漲 [S1]。全市場成交量較前期增加 [S1]。主要電子類股同步走強 [S1]。外資出現明顯買超 [S1]。
### 分析與推論
上述資料顯示市場買盤增強 [S1]。這反映出短線風險偏好上升 [S1]。
### 限制與後續觀察
仍需觀察收盤結果 [S1]。"""
    streams = iter([
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=initial), finish_reason="stop",
        )])]),
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=citation_repair), finish_reason="stop",
        )])]),
        iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=final_repair), finish_reason="stop",
        )])]),
    ])
    calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        calls.append(kwargs["messages"])
        return next(streams)

    def fake_validate(text, _sources, **_kwargs):
        invalid_sentence = "因此第二推論待刪 [S1]。"
        invalid = int(invalid_sentence in text)
        count = text.count("[S1]")
        return {
            "checked_sentences": count,
            "supported_sentences": max(0, count - invalid),
            "uncited_sentences": 0,
            "invalid_sentences": invalid,
            "quality_rejected_citations": 0,
            "contradicted_sentences": 0,
            "semantic_entailment_status": "disabled",
            "semantic_entailment_error": "",
            "details": ([{
                "sentence": invalid_sentence,
                "status": "invalid",
                "citations": [1],
            }] if invalid else []),
        }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(
        chat_response,
        "research_web",
        lambda *_args, **_kwargs: ([{
            "citation_id": 1,
            "title": "市場資料",
            "url": "https://example.com/market",
            "full_text": "市場資料",
            "adoption_status": "adopted",
        }], {"mode": "deep", "queries": ["市場"]}),
    )
    monkeypatch.setattr(chat_response, "validate_citations", fake_validate)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="高",
        request_messages=[{"role": "user", "content": "請完整分析市場"}],
        temperature=0.2, prompt="請完整分析市場",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
        web_tool_enabled=True, response_speed="完整",
        task_route={
            "task_type": "deep_research", "web_mode": "deep",
            "depth_contract": True,
        },
    )

    assert result["content"] == final_repair
    assert result["response_depth_audit"]["complete"] is True
    assert result["citation_audit"]["repair"]["post_citation_depth_repair"] is True
    assert len(calls) == 3


def test_web_repair_never_returns_an_empty_outline(monkeypatch):
    monkeypatch.setenv("BDBU_QA_CONTENT_POLICY", "repair")
    outputs = iter([
        "### 市場表現\n台股今日上漲 500 點。[S1]",
        "### 市場表現\n### 核心原因\n### 後續觀察",
    ])
    research_queries = []
    sources = [{
        "citation_id": 1,
        "title": "官方市場資料",
        "url": "https://example.com/market",
        "adoption_status": "adopted",
        "fetch_status": "ok",
        "quality_score": 95,
        "evidence_chunks": [{"text": "市場資料尚未公布今日收盤結果。"}],
    }]

    def fake_completion(_client, _reasoning, **_kwargs):
        content = next(outputs)
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])
        ])

    def fake_research(queries, existing, **_kwargs):
        research_queries.append(list(queries))
        return sources, {"mode": "quick", "queries": list(queries)}

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "research_web", fake_research)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "請幫我總結一下今天股市"}],
        temperature=0.2, prompt="請幫我總結一下今天股市",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
        web_tool_enabled=True,
        task_route={"task_type": "quick_web_lookup", "label": "快速網路查詢", "use_web": True, "web_mode": "quick"},
    )

    assert "公開資料不足" in result["content"]
    assert "### 市場表現" not in result["content"]
    assert result["citation_audit"]["status"] == "insufficient_evidence"
    assert result["citation_audit"]["repair"]["fallback"] == "insufficient_verified_evidence"
    assert any(any("台灣股市" in query for query in call) for call in research_queries)


def test_web_answer_with_zero_adopted_sources_cannot_bypass_citation_audit(monkeypatch):
    outputs = iter([
        "今天台股大漲 9999 點。",
        "### 今日行情\n資料不足。",
    ])

    def fake_completion(_client, _reasoning, **_kwargs):
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=next(outputs)))])
        ])

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(
        chat_response,
        "research_web",
        lambda queries, existing=None, **_kwargs: (
            [], {"mode": "quick", "queries": list(queries), "adopted_sources": 0}
        ),
    )

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "請整理今天台股"}],
        temperature=0.2, prompt="請整理今天台股",
        should_build_file=False, format_choice="自動判斷", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
        web_tool_enabled=True,
        task_route={"task_type": "quick_web_lookup", "label": "快速網路查詢", "use_web": True, "web_mode": "quick"},
    )

    assert result["content"] == "今天台股大漲 9999 點。"
    assert result["citation_audit"]["status"] == "completed_with_unverified_claims"
    assert result["citation_audit"]["content_policy"] == "preserve"
    assert any(
        warning["code"] == "citation_qa_audit_only"
        for warning in result.get("warnings", [])
    )


def test_chapter_messages_keep_section_owned_evidence_and_drop_history():
    chunks = [
        {
            "knowledge_id": f"K{index:012X}",
            "source": f"source-{index}.docx",
            "chunk_no": index,
            "text": ("藥品庫存與缺貨監測 " if index == 7 else "其他一般行政內容 ") + ("x" * 1200),
            "score": 1 / (index + 1),
        }
        for index in range(12)
    ]
    all_context = "\n\n".join(item["text"] for item in chunks)
    request_messages = [
        {"role": "system", "content": "system"},
        {"role": "assistant", "content": "old history that must not be repeated"},
        {
            "role": "user",
            "content": (
                f"<knowledge_base>{all_context}</knowledge_base>"
                "<task_attachments>template facts</task_attachments>"
                "<web_sources>（沒有）</web_sources>"
            ),
        },
    ]
    chapter = [
        {"section_id": "inventory", "title": "藥品庫存與缺貨監測", "tables": []},
        {"section_id": "security", "title": "系統安全", "tables": []},
    ]
    by_section = {
        "inventory": chunks[:8],
        "security": chunks[8:],
    }

    compact = chat_response._compact_chapter_messages(
        request_messages,
        "產生規格書",
        chunks,
        chapter,
        evidence_by_section=by_section,
        chapter_top_k=8,
    )
    compact_text = chat_response._message_text(compact[-1]["content"])

    assert "old history" not in str(compact)
    assert "template facts" in compact_text
    assert "Evidence for section_id=inventory" in compact_text
    assert "Evidence for section_id=security" in compact_text
    assert "K000000000007" in compact_text
    assert "K00000000000B" in compact_text


def test_chapter_messages_drop_all_template_contract_and_keep_active_template_section():
    global_contract = "\n".join(
        f"- section_id=section_{index} title=章節{index} locator=heading"
        for index in range(150)
    )
    request_messages = [
        {
            "role": "system",
            "content": (
                "base system\n<template_structure_contract>\n"
                + global_contract
                + "\n</template_structure_contract>\nbehavior"
            ),
        },
        {
            "role": "user",
            "content": (
                "<task_attachments>reference facts</task_attachments>"
                "<web_sources>（沒有）</web_sources>"
            ),
        },
    ]
    chapter = [{
        "section_id": "section_42",
        "title": "功能規格",
        "tables": [],
        "template_content": "CURRENT_SECTION_ONLY",
        "template_tables": {},
    }]

    compact = chat_response._compact_chapter_messages(
        request_messages,
        "產生文件",
        [],
        chapter,
        evidence_by_section={"section_42": []},
    )
    compact_text = str(compact)

    assert "<template_structure_contract>" not in compact_text
    assert "section_149" not in compact_text
    assert "base system" in compact_text
    assert "behavior" in compact_text
    assert "CURRENT_SECTION_ONLY" in compact_text
    assert "reference facts" in compact_text


def test_chapter_messages_tell_model_that_output_template_is_loaded_without_reference_text():
    chapter = [{
        "section_id": "functional",
        "title": "功能規格",
        "tables": [],
        "template_content": "範本原有章節",
    }]
    compact = chat_response._compact_chapter_messages(
        [{"role": "user", "content": "請依輸出範本產生 Word"}],
        "請依輸出範本產生 Word",
        [],
        chapter,
        evidence_by_section={"functional": []},
    )
    compact_text = chat_response._message_text(compact[-1]["content"])

    assert "<loaded_output_template>" in compact_text
    assert '"section_id": "functional"' in compact_text
    assert "輸出範本已成功載入" in compact_text
    assert "（沒有附件文字）" not in compact_text


def test_artifact_subtask_failure_does_not_discard_successful_sibling(monkeypatch):
    def fake_completion(_client, _reasoning, **_kwargs):
        content = (
            "<<<FILE:first.pdf>>>\n第一份\n<<<END_FILE>>>\n"
            "<<<FILE:second.pdf>>>\n第二份\n<<<END_FILE>>>"
        )
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=content), finish_reason="stop"
        )])])

    class PartiallyFailingArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            if request.name == "first.pdf":
                raise ValueError("render QA failed")
            return {"data": b"%PDF-ok", "name": request.name, "mime": "application/pdf"}

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", PartiallyFailingArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "產生兩份 PDF"}],
        temperature=0.2, prompt="產生兩份 PDF",
        should_build_file=True, format_choice="PDF 文件 (.pdf)", sources=[],
        docx_templates=[], report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert [item["name"] for item in result["artifacts"]] == ["second.pdf"]
    assert result["warnings"][-1]["code"] == "artifact_subtask_failed"
    assert result["warnings"][-1]["artifact"] == "first.pdf"


@pytest.mark.office
def test_template_document_uses_one_model_call_and_local_word_fill(monkeypatch, tmp_path):
    template = Document()
    template.add_heading("Original heading", level=1)
    template.add_paragraph("Original body")
    template_bytes = BytesIO()
    template.save(template_bytes)

    model_calls = []
    model_output = (
        "<<<FILE: result.docx>>>\n[[SECTION:originalheading]]\n"
        "# Updated heading\nUpdated body\n<<<END_FILE>>>"
    )

    def fake_completion(client, reasoning, **kwargs):
        model_calls.append(kwargs)
        return iter(
            [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=model_output))])]
        )

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1",
        api_key="test",
        request_timeout=30,
        model="test-model",
        reasoning_level="中",
        request_messages=[{"role": "user", "content": "產生 Word"}],
        temperature=0.2,
        prompt="依範本產生 Word 文件",
        should_build_file=True,
        format_choice="Word 文件 (.docx)",
        sources=[],
        docx_templates=[{"name": "template.docx", "data": template_bytes.getvalue()}],
        report=lambda *args, **kwargs: None,
        cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
        agent_tools_enabled=False,
        workspace=tmp_path,
        kb_dir=tmp_path,
        task_route={
            "task_type": "template_document",
            "label": "高保真範本文件",
            "use_web": False,
        },
    )

    assert len(model_calls) == 1
    assert len(result["artifacts"]) == 1
    assert result["artifacts"][0]["template_audit"]["model_calls"] == 0
    generated = Document(BytesIO(result["artifacts"][0]["data"]))
    assert generated.paragraphs[0].text == "Updated heading"
    assert generated.paragraphs[1].text == "Updated body"


def test_long_document_chapters_are_validated_and_checkpointed_as_document_ir(monkeypatch, tmp_path):
    template = Document()
    for index in range(1, 8):
        template.add_heading(f"Section {index}", level=1)
        template.add_paragraph(f"old body {index}")
    stream = BytesIO()
    template.save(stream)
    requests = []
    model_calls = []
    batch_search_calls = []

    def fake_search_many_batch(requests):
        batch_search_calls.append(requests)
        return [[] for _request in requests]

    def fake_completion(client, reasoning, **kwargs):
        model_calls.append(kwargs)
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        output = json.dumps({
            "schema_version": 2,
            "sections": [
                {
                    "section_id": item["section_id"],
                    "title": item["title"],
                    "blocks": [{"type": "paragraph", "text": f"完整內容 {item['section_id']}"}],
                }
                for item in contracts
            ],
        }, ensure_ascii=False)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=output))])])

    class FakeArtifactService:
        def __init__(self, **kwargs):
            pass

        def create(self, request):
            requests.append(request)
            return {
                "data": b"document-ir-artifact", "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {"input_contract": "DocumentIR"},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)
    checkpoint = tmp_path / "checkpoints.sqlite3"

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "產生完整 Word"}],
        temperature=0.2, prompt="依範本產生完整 Word 文件", should_build_file=True,
        format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "long-template.docx", "data": stream.getvalue()}],
        report=lambda *args, **kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda handler: None, checkpoint_database=checkpoint,
        knowledge_search_many_batch=fake_search_many_batch,
    )

    # One single-section pilot proves the contract before one high-context
    # bulk batch; the former four-section plan required an extra model call.
    assert len(model_calls) == 2
    assert [len(items) for items in batch_search_calls] == [7, 7]
    assert len(requests) == 1
    assert requests[0].document_ir is not None
    assert len(requests[0].document_ir.sections) == 7
    assert requests[0].template_id.startswith("TPL")
    assert result["artifacts"][0]["data"] == b"document-ir-artifact"
    with sqlite3.connect(checkpoint) as connection:
        ir_rows = connection.execute(
            "SELECT COUNT(*) FROM document_chapters WHERE ir_json<>''"
        ).fetchone()[0]
    assert ir_rows == 7
    with sqlite3.connect(checkpoint) as connection:
        attempts = connection.execute(
            "SELECT COUNT(*) FROM document_chapter_attempts WHERE status='validated'"
        ).fetchone()[0]
    assert attempts == 7
    assert all(
        "response_format" in call and call["response_format"]["type"] == "json_schema"
        for call in model_calls
    )
    assert all(
        "JSON Schema: {" not in call["messages"][0]["content"]
        for call in model_calls
    )


def test_gpt_oss_document_uses_content_draft_then_small_section_ir_conversion(
    monkeypatch, tmp_path
):
    template = Document()
    template.add_heading("Requirements", level=1)
    template.add_paragraph("old body")
    stream = BytesIO()
    template.save(stream)
    calls = []

    def fake_completion(_client, reasoning, **kwargs):
        calls.append({"reasoning": reasoning, **kwargs})
        if kwargs["model"] == "gemma-4-31b":
            content = "Requirements 完整內容草稿。"
        else:
            contracts = json.loads(
                re.search(r"Contracts: ([^\n]+)", kwargs["messages"][0]["content"]).group(1)
            )
            content = json.dumps({
                "schema_version": 2,
                "sections": [{
                    "section_id": item["section_id"],
                    "title": item["title"],
                    "blocks": [{"type": "paragraph", "text": "完整需求內容。"}],
                } for item in contracts],
            }, ensure_ascii=False)
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=content), finish_reason="stop"
        )])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            return {
                "data": b"two-stage", "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {},
            }

    monkeypatch.setenv("BDBU_DOCUMENT_TWO_STAGE", "true")
    monkeypatch.setenv("BDBU_DOCUMENT_CONTENT_MODEL", "gemma-4-31b")
    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="gpt-oss-20b", reasoning_level="高",
        request_messages=[{"role": "user", "content": "依範本產生 Word"}],
        temperature=0.2, prompt="依範本產生 Word",
        should_build_file=True, format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
        report=lambda *_args, **_kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
        checkpoint_database=tmp_path / "two-stage.sqlite3",
    )

    assert [(call["model"], call["reasoning"]) for call in calls] == [
        ("gemma-4-31b", "中"), ("gpt-oss-20b", "低")
    ]
    structure_messages = str(calls[1]["messages"])
    assert "<content_draft>" in structure_messages
    assert "完整內容草稿" in structure_messages
    assert calls[1]["response_format"]["json_schema"]["schema"]["title"] == (
        "BDBU SectionIR transport"
    )
    assert result["artifacts"][0]["data"] == b"two-stage"


def test_document_schema_is_added_to_prompt_only_after_response_format_rejection(
    monkeypatch, tmp_path
):
    template = Document()
    template.add_heading("Requirements", level=1)
    template.add_paragraph("old body")
    stream = BytesIO()
    template.save(stream)
    calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise TypeError("response_format json_schema is unsupported")
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        if kwargs.get("context_update"):
            kwargs["context_update"]({
                "status": "unchanged",
                "active_model": "schema-qualified-fallback",
                "original_estimated_tokens": 100,
                "final_estimated_tokens": 100,
                "kept_evidence_ids": [],
            })
        payload = {
            "schema_version": 2,
            "sections": [{
                "section_id": item["section_id"],
                "title": item["title"],
                "blocks": [{"type": "paragraph", "text": "complete requirements"}],
            } for item in contracts],
        }
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=json.dumps(payload))
        )])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            return {
                "data": b"schema-fallback", "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)
    checkpoint = tmp_path / "schema-fallback.sqlite3"

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="primary", fallback_models=["schema-qualified-fallback"],
        reasoning_level="中",
        request_messages=[{"role": "user", "content": "產生 Word"}],
        temperature=0.2, prompt="依範本產生 Word", should_build_file=True,
        format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
        report=lambda *_args, **_kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
        checkpoint_database=checkpoint,
    )

    assert len(calls) == 2
    native_call, prompt_call = calls
    assert native_call["fallback_models"] == ["schema-qualified-fallback"]
    assert prompt_call["fallback_models"] == ["schema-qualified-fallback"]
    assert "response_format" in native_call
    assert "JSON Schema: {" not in native_call["messages"][0]["content"]
    assert "response_format" not in prompt_call
    full_schema = json.dumps(
        native_call["response_format"]["json_schema"]["schema"], ensure_ascii=False
    )
    assert prompt_call["messages"][0]["content"].count(full_schema) == 1
    assert result["actual_model"] == "schema-qualified-fallback"
    with sqlite3.connect(checkpoint) as connection:
        actual_model, context_json = connection.execute(
            "SELECT actual_model,context_audit_json FROM document_chapter_attempts "
            "WHERE status='validated'"
        ).fetchone()
    assert actual_model == "schema-qualified-fallback"
    assert json.loads(context_json)["response_format_mode"] == "prompt_fallback"


def test_formal_document_fails_closed_and_marks_needs_repair_after_invalid_json(monkeypatch, tmp_path):
    template = Document()
    template.add_heading("Requirements", level=1)
    template.add_paragraph("old body")
    stream = BytesIO()
    template.save(stream)
    artifact_calls = []

    def fake_completion(_client, _reasoning, **_kwargs):
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content="[[SECTION:requirements]]\nlegacy body")
        )])])

    class ForbiddenArtifactService:
        def __init__(self, **_kwargs):
            artifact_calls.append("constructed")

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", ForbiddenArtifactService)
    checkpoint = tmp_path / "strict-checkpoints.sqlite3"

    with pytest.raises(ValueError, match="needs_repair|strict JSON"):
        chat_response.generate_response(
            base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
            model="test-model", reasoning_level="中",
            request_messages=[{"role": "user", "content": "產生 Word"}],
            temperature=0.2, prompt="依範本產生 Word", should_build_file=True,
            format_choice="Word 文件 (.docx)", sources=[],
            docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
            report=lambda *args, **kwargs: None, cancelled=lambda: False,
            register_cancel_handler=lambda handler: None,
            checkpoint_database=checkpoint,
        )

    assert artifact_calls == []
    with sqlite3.connect(checkpoint) as connection:
        status = connection.execute(
            "SELECT status FROM document_chapters"
        ).fetchone()[0]
        attempt_statuses = {
            row[0] for row in connection.execute(
                "SELECT status FROM document_chapter_attempts"
            )
        }
    assert status == "needs_repair"
    assert attempt_statuses == {"failed"}


def test_partial_document_delivers_candidate_and_keeps_failed_section_checkpoint(
    monkeypatch, tmp_path
):
    template = Document()
    template.add_heading("Section One", level=1)
    template.add_paragraph("old one")
    template.add_heading("Section Two", level=1)
    template.add_paragraph("old two")
    stream = BytesIO()
    template.save(stream)
    artifact_requests = []

    def fake_completion(_client, _reasoning, **kwargs):
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        if len(contracts) > 1:
            contract = contracts[0]
            content = json.dumps({
                "schema_version": 2,
                "sections": [{
                    "section_id": contract["section_id"],
                    "blocks": [{"type": "paragraph", "text": "completed section"}],
                }],
            })
        else:
            content = "not-json"
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=content), finish_reason="stop"
        )])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            artifact_requests.append(request)
            return {
                "data": b"partial-candidate",
                "name": "partial_候選.docx",
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {"candidate_only": True},
            }

    monkeypatch.setenv("BDBU_DOCUMENT_TWO_STAGE", "false")
    monkeypatch.setattr(chat_response, "OpenAI", lambda **_kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)
    checkpoint = tmp_path / "partial.sqlite3"

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "依範本產生 Word"}],
        temperature=0.2, prompt="依範本產生 Word",
        should_build_file=True, format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
        report=lambda *_args, **_kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
        checkpoint_database=checkpoint,
    )

    assert result["artifacts"][0]["name"] == "partial_候選.docx"
    assert len(artifact_requests) == 1
    document_ir = artifact_requests[0].document_ir
    assert len(document_ir.sections) == 1
    assert len(document_ir.metadata["needs_repair_section_ids"]) == 1
    assert any(
        warning["code"] == "partial_document_needs_repair"
        for warning in document_ir.warnings
    )
    with sqlite3.connect(checkpoint) as connection:
        statuses = {
            row[0] for row in connection.execute("SELECT status FROM document_chapters")
        }
    assert statuses == {"complete", "needs_repair"}


def test_multiple_templates_produce_separate_artifacts_with_strict_json_fixture(monkeypatch, tmp_path):
    templates = []
    for index in range(2):
        template = Document()
        template.add_heading(f"Template {index + 1}", level=1)
        template.add_paragraph("old body")
        stream = BytesIO()
        template.save(stream)
        templates.append({"name": f"template-{index + 1}.docx", "data": stream.getvalue()})
    model_calls = []

    def fake_completion(_client, _reasoning, **kwargs):
        model_calls.append(kwargs)
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        payload = {
            "schema_version": 2,
            "sections": [{
                "section_id": contract["section_id"],
                "title": contract["title"],
                "blocks": [{
                    "type": "paragraph",
                    "text": f"strict content for {contract['section_id']}",
                }],
            } for contract in contracts],
        }
        return iter([SimpleNamespace(choices=[SimpleNamespace(
            delta=SimpleNamespace(content=json.dumps(payload))
        )])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            return {
                "data": request.name.encode(),
                "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {"input_contract": "DocumentIR"},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "產生兩份 Word"}],
        temperature=0.2, prompt="依兩個範本產生 Word", should_build_file=True,
        format_choice="Word 文件 (.docx)", sources=[], docx_templates=templates,
        report=lambda *args, **kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
        checkpoint_database=tmp_path / "multi.sqlite3",
    )

    assert len(model_calls) == 2
    assert [item["name"] for item in result["artifacts"]] == [
        "template-1_產出.docx", "template-2_產出.docx",
    ]
    assert all("response_format" in call for call in model_calls)


def test_document_retrieves_the_full_index_independently_for_each_section(monkeypatch, tmp_path):
    template = Document()
    template.add_heading("Inventory monitoring", level=1)
    template.add_paragraph("old inventory")
    template.add_heading("Security design", level=1)
    template.add_paragraph("old security")
    stream = BytesIO()
    template.save(stream)
    search_calls = []
    artifact_requests = []

    def fake_search_many(queries, **kwargs):
        search_calls.append(list(queries))
        number = len(search_calls)
        return [{
            "knowledge_id": f"K{number:012X}",
            "source": f"source-{number}.docx",
            "chunk_no": 0,
            "text": f"{queries[0]} 系統必須提供可驗證的完整需求內容。",
            "score": 0.6,
        }]

    def fake_completion(client, reasoning, **kwargs):
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        knowledge_ids = list(dict.fromkeys(re.findall(r"K[0-9A-F]{12}", str(kwargs["messages"]))))
        content = json.dumps({
            "schema_version": 2,
            "sections": [
                {
                    "section_id": item["section_id"],
                    "title": item["title"],
                    "blocks": [{
                        "type": "paragraph",
                        "text": f"系統必須提供可驗證的完整需求內容。[{knowledge_ids[index]}]",
                    }],
                }
                for index, item in enumerate(contracts)
            ],
        }, ensure_ascii=False)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=content))])])

    class FakeArtifactService:
        def __init__(self, **kwargs):
            self.knowledge_audit = kwargs.get("knowledge_audit")

        def create(self, request):
            artifact_requests.append((request, self.knowledge_audit))
            return {
                "data": b"section-aware", "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "依知識庫建立 Word"}],
        temperature=0.2, prompt="依知識庫建立 Word 文件", should_build_file=True,
        format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
        report=lambda *args, **kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
        checkpoint_database=tmp_path / "checkpoints.sqlite3",
        knowledge_search_many=fake_search_many,
        knowledge_top_k=8,
    )

    assert len(search_calls) == 2
    assert "Inventory monitoring" in search_calls[0][0]
    assert "Security design" in search_calls[1][0]
    assert len(result["knowledge_map"]) == 2
    assert result["knowledge_audit"]["coverage_ratio"] == 1.0
    assert artifact_requests[0][1]["status"] == "pass"
    prompt_ids = {
        section.section_id: section.metadata.get("prompt_evidence_ids")
        for section in artifact_requests[0][0].document_ir.sections
    }
    assert prompt_ids == {
        "inventorymonitoring": ["K000000000001"],
        "securitydesign": ["K000000000002"],
    }


def test_grounding_model_repair_is_capped_for_large_documents(monkeypatch, tmp_path):
    template = Document()
    for index in range(12):
        template.add_heading(f"Requirement {index}", level=1)
        template.add_paragraph("old")
    stream = BytesIO()
    template.save(stream)
    model_calls = []

    def fake_search_many(queries, **_kwargs):
        return [{
            "knowledge_id": "K123456789ABC",
            "source": "policy.docx",
            "chunk_no": 0,
            "text": f"{queries[0]} 系統必須提供正確需求與驗證機制。",
            "score": 0.7,
        }]

    def fake_completion(client, reasoning, **kwargs):
        model_calls.append(kwargs)
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: ([^\n]+)", instruction).group(1))
        output = json.dumps({
            "schema_version": 2,
            "sections": [
                {
                    "section_id": item["section_id"],
                    "title": item["title"],
                    "blocks": [
                        {"type": "paragraph", "text": "第一項需求必須完整實作。[KFFFFFFFFFFFF]"},
                        {"type": "paragraph", "text": "第二項需求必須完成驗證。[KFFFFFFFFFFFF]"},
                    ],
                }
                for item in contracts
            ],
        }, ensure_ascii=False)
        return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=output))])])

    class FakeArtifactService:
        def __init__(self, **_kwargs):
            pass

        def create(self, request):
            return {
                "data": b"bounded-repairs", "name": request.name,
                "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "template_audit": {},
            }

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(chat_response, "ArtifactService", FakeArtifactService)

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "建立需求文件"}],
        temperature=0.2, prompt="依知識庫建立 Word 文件", should_build_file=True,
        format_choice="Word 文件 (.docx)", sources=[],
        docx_templates=[{"name": "template.docx", "data": stream.getvalue()}],
        report=lambda *args, **kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
        checkpoint_database=tmp_path / "checkpoints.sqlite3",
        knowledge_search_many=fake_search_many,
    )

    # High-context packing reduces the base batches while the two local hard
    # repairs remain independently capped.
    assert len(model_calls) == 5
    assert result["artifacts"][0]["data"] == b"bounded-repairs"


@pytest.mark.parametrize("should_build_file", [False, True])
def test_direct_model_failure_propagates_to_failed_job(monkeypatch, should_build_file):
    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(
        chat_response,
        "create_completion",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("model timeout")),
    )

    with pytest.raises(TimeoutError, match="model timeout"):
        chat_response.generate_response(
            base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
            model="test-model", reasoning_level="中",
            request_messages=[{"role": "user", "content": "請回答"}],
            temperature=0.2, prompt="請回答", should_build_file=should_build_file,
            format_choice="Word 文件 (.docx)" if should_build_file else "自動判斷",
            sources=[], docx_templates=[],
            report=lambda *args, **kwargs: None, cancelled=lambda: False,
            register_cancel_handler=lambda handler: None,
        )
