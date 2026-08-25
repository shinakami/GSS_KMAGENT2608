from io import BytesIO
from types import SimpleNamespace

from docx import Document

from src.bdbu_agent import chat_response
import json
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


def test_chapter_messages_keep_relevant_knowledge_and_drop_history():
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
    chapter = [{"section_id": "inventory", "title": "藥品庫存與缺貨監測", "tables": []}]

    compact = chat_response._compact_chapter_messages(
        request_messages, "產生規格書", chunks, chapter
    )
    compact_text = chat_response._message_text(compact[-1]["content"])

    assert "old history" not in str(compact)
    assert "template facts" in compact_text
    assert "K000000000007" in compact_text
    assert len(compact_text) < len(all_context) * 0.7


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

    def fake_completion(client, reasoning, **kwargs):
        model_calls.append(kwargs)
        instruction = kwargs["messages"][0]["content"]
        contracts = json.loads(re.search(r"Contracts: (.*?)\nJSON Schema:", instruction).group(1))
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
    )

    assert len(model_calls) == 2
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
            "SELECT COUNT(*) FROM document_chapter_attempts WHERE status='received'"
        ).fetchone()[0]
    assert attempts == 7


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
        contracts = json.loads(re.search(r"Contracts: (.*?)\nJSON Schema:", instruction).group(1))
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
        contracts = json.loads(re.search(r"Contracts: (.*?)\nJSON Schema:", instruction).group(1))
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


def test_direct_model_failure_returns_recoverable_response_instead_of_failed_job(monkeypatch):
    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(
        chat_response,
        "create_completion",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("model timeout")),
    )

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1", api_key="test", request_timeout=30,
        model="test-model", reasoning_level="中",
        request_messages=[{"role": "user", "content": "請回答"}],
        temperature=0.2, prompt="請回答", should_build_file=False,
        format_choice="自動判斷", sources=[], docx_templates=[],
        report=lambda *args, **kwargs: None, cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
    )

    assert "模型生成未能完成" in result["content"]
    assert result["warnings"][0]["code"] == "model_generation_degraded"
