from io import BytesIO
from types import SimpleNamespace

from docx import Document

from src.bdbu_agent import chat_response
import json
import pytest
import re
import sqlite3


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

    # Twelve sections become three adaptive batches plus at most two local hard repairs.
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
