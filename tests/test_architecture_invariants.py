from pathlib import Path

import pytest
from docx import Document
from io import BytesIO

from src.bdbu_agent.llm_client import create_completion
from src.bdbu_agent.office_toolchain import preflight_docx_template
from src.bdbu_agent.artifact_service import ArtifactRequest, ArtifactService
from src.bdbu_agent.document_ir import parse_document_ir, template_id


MODELS = ["gemma-4-31b", "gemma-4-26b-a4b", "gpt-oss-20b"]


def test_no_production_module_bypasses_artifact_service():
    source_root = Path(__file__).parents[1] / "src" / "bdbu_agent"
    offenders = []
    for path in source_root.glob("*.py"):
        if path.name in {"artifact_builder.py", "artifact_service.py"}:
            continue
        if "build_artifact(" in path.read_text(encoding="utf-8"):
            offenders.append(path.name)
    assert offenders == []


@pytest.mark.parametrize("model", MODELS)
def test_all_configured_models_use_the_same_resilient_completion_contract(model):
    class Completions:
        def create(self, **kwargs):
            return kwargs

    client = type("Client", (), {
        "base_url": f"http://contract-{model}/v1",
        "chat": type("Chat", (), {"completions": Completions()})(),
    })()
    result = create_completion(
        client, "中", model=model, fallback_models=[],
        messages=[{"role": "user", "content": "BDBU contract"}],
    )
    assert result["model"] == model
    assert result["messages"][-1]["content"] == "BDBU contract"


def test_real_reference_template_pipeline_when_fixture_is_available(monkeypatch):
    candidates = [
        Path.home() / "Downloads" / "CP4111F03-系統需求分析規格書v5.1.docx",
        Path.home() / "Downloads" / "CP4111F03-系統需求分析規格書_藥品供應AI智慧監測系統.docx",
    ]
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        pytest.skip("real reference template is not installed")
    data = path.read_bytes()
    preflight = preflight_docx_template(data, path.name)
    assert preflight["compatible"] is True
    assert preflight["sections"] >= 1

    # Keep this regression deterministic and fast: use the first stable target
    # and bypass external Office rendering, which has its own dedicated tests.
    from src.bdbu_agent.office_toolchain import extract_docx_section_map
    section = extract_docx_section_map(data)[0]
    identity = template_id(data)
    document = parse_document_ir(
        f"[[SECTION:{section['section_id']}]]\nBDBU 真實範本回歸測試內容",
        expected_sections=[section], template_identity=identity,
    )
    monkeypatch.setattr(
        ArtifactService, "_qa", staticmethod(lambda _data, _name, **_kwargs: {
            "status": "rendered", "message": "test", "pages": 1, "warnings": []
        })
    )
    monkeypatch.setattr(
        "src.bdbu_agent.artifact_service.render_preview",
        lambda _data, _name: {"status": "rendered", "message": "test", "images": [b"page"]},
    )
    service = ArtifactService(docx_templates=[{
        "name": path.name, "data": data, "template_id": identity, "preflight": preflight,
    }])
    artifact = service.create(ArtifactRequest(
        name="real-template-output.docx", format_label="Word 文件 (.docx)",
        content="", document_ir=document, template_id=identity,
    ))
    Document(BytesIO(artifact["data"]))
    assert artifact["template_audit"]["package_validation"]["status"] == "valid"
