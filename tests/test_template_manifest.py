from io import BytesIO

from docx import Document

from src.bdbu_agent.template_manifest import TemplateManifestStore, compile_template
from src.bdbu_agent.document_workflow import prepare_docx_templates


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


def test_prepared_template_uses_manifest_layout_roles_over_stale_attachment_sections(tmp_path):
    document = Document()
    cover = document.add_table(rows=1, cols=1)
    cover.cell(0, 0).text = "專案名稱需求規格書"
    document.add_heading("需求說明", level=1)
    document.add_paragraph("範本內容")
    stream = BytesIO()
    document.save(stream)
    stale_sections = [{
        "section_id": "document",
        "tables": [{
            "table_id": "stale-cover", "fields": [],
        }],
        "template_tables": {"stale-cover": "專案名稱需求規格書"},
    }]

    prepared = prepare_docx_templates(
        [{"name": "template.docx", "data": stream.getvalue(), "sections": stale_sections}],
        report=lambda *_args, **_kwargs: None,
        manifest_directory=tmp_path / "manifests",
    )

    document_section = next(
        item for item in prepared.templates[0]["sections"]
        if item["section_id"] == "document"
    )
    decorative = document_section["tables"][0]
    assert decorative["role"] == "decorative"
    assert decorative["writable"] is False
    assert document_section["template_tables"] == {}
