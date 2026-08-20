from io import BytesIO
from types import SimpleNamespace

from docx import Document

from src.bdbu_agent import chat_response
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
        section_ids = list(dict.fromkeys(re.findall(r"\[\[SECTION:([^\]]+)\]\]", instruction)))
        output = "\n".join(
            f"[[SECTION:{section_id}]]\n完整內容 {section_id}" for section_id in section_ids
        )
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
    assert ir_rows == 2
