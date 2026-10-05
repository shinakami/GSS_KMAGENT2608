import json
from src.bdbu_agent.artifact_delivery import delivery_item, delivery_manifest, requested_deliverables
from tests.test_tool_orchestrator import make_context
from src.bdbu_agent import tool_orchestrator


def test_candidate_and_top_level_gate_never_count_as_formal():
    artifact = {"name": "x.docx", "quality_gate": {"status": "failed"}}
    assert delivery_item(artifact, requested_format="docx")["status"] == "candidate"
    artifact = {"name": "x_候選.docx", "template_audit": {"candidate_only": True}}
    result = delivery_item(artifact, requested_format="pdf")
    assert result["actual_format"] == "Word 文件 (.docx)"
    assert result["status"] == "candidate"


def test_visual_audit_reports_unpaired_pages():
    from io import BytesIO
    from PIL import Image
    from src.bdbu_agent.artifact_service import audit_visual_fidelity
    stream = BytesIO()
    Image.new('RGB', (100, 150), 'white').save(stream, format='PNG')
    page = stream.getvalue()
    result = audit_visual_fidelity({'images': [page]}, {'images': [page, page]})
    assert result['status'] == 'warning'
    assert result['pages'][1]['body_anomalies'] == ['page_missing_from_one_side']


def test_manifest_requires_distinct_files_and_requested_count():
    expected = requested_deliverables("請輸出兩份PDF文件")
    assert len(expected) == 2
    manifest = delivery_manifest(expected, [{"name": "one.pdf"}])
    assert manifest["delivered_count"] == 1
    assert manifest["status"] == "partial"
    named = [{"name": "same.pdf", "format": "pdf"}] * 2
    assert delivery_manifest(named, [{"name": "same.pdf"}])["delivered_count"] == 1
    assert delivery_manifest(named, [{"name": "same.pdf"}] * 2)["delivered_count"] == 1


def test_long_pptx_paragraph_is_split_without_losing_characters():
    from io import BytesIO
    from pptx import Presentation
    from src.bdbu_agent.artifact_builder import build_artifact
    text = "完整內容" * 200
    data, _, _ = build_artifact('# 報告\n' + text, 'PowerPoint 簡報 (.pptx)', 'test')
    slides = Presentation(BytesIO(data)).slides
    assert len(slides) > 1
    body = ''.join(''.join(p.text for p in s.placeholders[1].text_frame.paragraphs) for s in slides)
    assert body == text


def test_tool_returns_actual_format_and_propagates_document_policy(tmp_path, monkeypatch):
    context = make_context(tmp_path)
    context.task = "依知識庫輸出PDF"
    context.document_strategy = "嚴格版面"
    captured = {}
    class Service:
        def __init__(self, **kwargs):
            captured.update(kwargs)
        def create(self, request):
            return {"name": "x_候選內容.txt", "quality_gate": {"status": "failed"}, "qa_levels": {"status": "blocked"}}
    monkeypatch.setattr(tool_orchestrator, "ArtifactService", Service)
    raw = tool_orchestrator.execute_tool(context, "create_file", {"name": "x.pdf", "format": "pdf", "content": "內容"})
    result = json.loads(raw)
    # execute_tool returns a versioned envelope.
    payload = result.get("data", result)
    if isinstance(payload, str):
        payload = json.loads(payload)
    assert payload["format"] == "純文字 (.txt)"
    assert payload["delivery"]["status"] == "candidate"
    assert captured["document_strategy"] == "嚴格版面"
    assert captured["knowledge_audit"] is not None
