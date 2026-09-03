from io import BytesIO

from docx import Document

from src.bdbu_agent.template_manifest import TemplateManifestStore, compile_template


def _template_bytes() -> bytes:
    document = Document()
    document.add_heading("需求說明", level=1)
    document.add_paragraph("範本內容")
    stream = BytesIO()
    document.save(stream)
    return stream.getvalue()


def test_template_manifest_is_content_addressed_and_reused(tmp_path):
    source = _template_bytes()
    store = TemplateManifestStore(tmp_path / "manifests")
    first = compile_template(source, "template.docx", store=store)
    second = compile_template(source, "renamed.docx", store=store)

    assert first.preflight["compatible"] is True
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.data == first.data
    assert second.template_id == first.template_id
    assert second.manifest["name"] == "renamed.docx"


def test_corrupt_cached_template_is_recompiled(tmp_path):
    source = _template_bytes()
    store = TemplateManifestStore(tmp_path / "manifests")
    first = compile_template(source, "template.docx", store=store)
    document_path = next((tmp_path / "manifests").glob("*.docx"))
    document_path.write_bytes(b"corrupt")

    rebuilt = compile_template(source, "template.docx", store=store)

    assert rebuilt.cache_hit is False
    assert rebuilt.data == first.data
