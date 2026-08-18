from io import BytesIO
from types import SimpleNamespace

from docx import Document

from src.bdbu_agent import chat_response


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
