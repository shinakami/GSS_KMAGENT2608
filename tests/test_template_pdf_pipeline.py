from io import BytesIO
from types import SimpleNamespace

import pytest
from docx import Document
from pypdf import PdfReader

from src.bdbu_agent import chat_response
from src.bdbu_agent.office_toolchain import convert_docx_to_pdf


@pytest.mark.office
def test_template_pdf_is_built_from_docx_then_converted(monkeypatch, tmp_path):
    template = Document()
    template.add_heading("Reference section", level=1)
    template.add_paragraph("Original template body")
    template.add_table(rows=1, cols=2)
    template.tables[0].cell(0, 0).text = "Fixed A"
    template.tables[0].cell(0, 1).text = "Fixed B"
    template_bytes = BytesIO()
    template.save(template_bytes)
    model_output = (
        "<<<FILE: result.pdf>>>\n[[SECTION:referencesection]]\n"
        "# Updated section\nUpdated body\n<<<END_FILE>>>"
    )

    def fake_completion(client, reasoning, **kwargs):
        return iter([
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=model_output))])
        ])

    monkeypatch.setattr(chat_response, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(chat_response, "create_completion", fake_completion)
    monkeypatch.setattr(
        chat_response,
        "convert_docx_to_pdf",
        lambda data, name: convert_docx_to_pdf(data, name, prefer_word=False),
    )

    result = chat_response.generate_response(
        base_url="http://model.invalid/v1",
        api_key="test",
        request_timeout=30,
        model="test-model",
        reasoning_level="中",
        request_messages=[{"role": "user", "content": "Create PDF from template"}],
        temperature=0.2,
        prompt="Create a PDF preserving the uploaded Word template",
        should_build_file=True,
        format_choice="PDF 文件 (.pdf)",
        sources=[],
        docx_templates=[{"name": "reference.docx", "data": template_bytes.getvalue()}],
        report=lambda *args, **kwargs: None,
        cancelled=lambda: False,
        register_cancel_handler=lambda handler: None,
        workspace=tmp_path,
        kb_dir=tmp_path,
        task_route={"task_type": "template_document", "label": "template", "use_web": False},
    )

    artifact = result["artifacts"][0]
    reader = PdfReader(BytesIO(artifact["data"]))
    assert artifact["name"].endswith(".pdf")
    assert artifact["data"].startswith(b"%PDF")
    assert "ReportLab" not in str(reader.metadata.producer or "")
    assert artifact["template_audit"]["template_fidelity"]["status"] == "preserved"
    assert "Updated section" in (reader.pages[0].extract_text() or "")
