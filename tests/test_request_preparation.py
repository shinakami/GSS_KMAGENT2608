from src.bdbu_agent import request_preparation
from src.bdbu_agent.request_preparation import (
    AttachmentBudgetExceeded,
    prepare_agent_attachments_in_background,
    prepare_request_in_background,
)
from io import BytesIO
from docx import Document
from pypdf import PdfWriter
import pytest


class FakeKnowledgeIndex:
    def __init__(self):
        self.refreshed = False
        self.searched = False
        self.search_kwargs = {}

    def refresh(self, folder, **_kwargs):
        self.refreshed = True
        return {"errors": [], "files": 1, "chunks": 1}

    def search_many(self, queries, **_kwargs):
        self.searched = True
        self.search_kwargs = dict(_kwargs)
        return [{
            "knowledge_id": "K123456789ABC",
            "source": "knowledge.txt",
            "location": "",
            "text": "BDBU 知識內容",
            "score": 0.8,
        }]


def test_costly_attachment_and_knowledge_preparation_runs_through_background_function(tmp_path):
    attachment = tmp_path / "input.txt"
    attachment.write_text("附件內容", encoding="utf-8")
    knowledge = FakeKnowledgeIndex()
    events = []
    prepared = prepare_request_in_background(
        prompt="依知識庫回答",
        is_chat=False,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=[{
            "name": attachment.name,
            "path": str(attachment),
            "role": "reference",
            "source": "upload",
        }],
        external_tool_context="",
        task_route={"task_type": "knowledge_query"},
        format_choice="自動判斷",
        knowledge_index=knowledge,
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *args, **kwargs: events.append((args, kwargs)),
        cancelled=lambda: False,
    )
    assert knowledge.refreshed and knowledge.searched
    assert knowledge.search_kwargs["retrieval_mode"] == "off"
    assert "附件內容" in str(prepared["request_messages"])
    assert "BDBU 知識內容" in str(prepared["request_messages"])
    assert events


def test_pdf_to_word_request_is_disclosed_as_content_rebuild_candidate(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    payload = BytesIO()
    writer.write(payload)
    source = tmp_path / "source.pdf"
    source.write_bytes(payload.getvalue())

    prepared = prepare_request_in_background(
        prompt="轉成 Word 並保持相同排版",
        is_chat=True,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=[{
            "name": source.name, "path": str(source), "role": "source", "source": "upload",
        }],
        external_tool_context="",
        task_route={"task_type": "template_document"},
        format_choice="Word 文件 (.docx)",
        knowledge_index=FakeKnowledgeIndex(),
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False,
    )

    assert prepared["input_notices"]
    assert prepared["capability_constraints"] == [{
        "source_name": "source.pdf",
        "source_format": "pdf",
        "target_format": "docx",
        "capability": "content_rebuild_only",
        "preserve_layout_requested": True,
        "message": prepared["input_notices"][0],
    }]
    assert "內容重建候選" in prepared["input_notices"][0]
    assert "不能宣稱" in str(prepared["request_messages"])


def _write_docx(path, text):
    document = Document()
    document.add_heading(text, level=1)
    document.add_paragraph("body")
    document.save(path)


def _prepare_chat(tmp_path, *, prompt="建立 Word", attachments=()):
    return prepare_request_in_background(
        prompt=prompt,
        is_chat=True,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=list(attachments),
        external_tool_context="",
        task_route={"task_type": "template_document"},
        format_choice="Word 文件 (.docx)",
        knowledge_index=FakeKnowledgeIndex(),
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False,
    )


def test_multiple_auto_template_docx_uses_only_unique_filename_hint(tmp_path):
    template = tmp_path / "需求規格範本.docx"
    reference = tmp_path / "既有系統說明.docx"
    _write_docx(template, "範本章節")
    _write_docx(reference, "參考章節")

    prepared = _prepare_chat(tmp_path, attachments=[
        {"name": template.name, "path": str(template), "role": "template"},
        {"name": reference.name, "path": str(reference), "role": "template"},
    ])

    assert [item["name"] for item in prepared["docx_templates"]] == [template.name]
    assert "參考章節" in str(prepared["request_messages"])


def test_ambiguous_multiple_template_docx_fails_before_generation(tmp_path):
    first = tmp_path / "需求規格v1.docx"
    second = tmp_path / "系統設計v1.docx"
    _write_docx(first, "一")
    _write_docx(second, "二")

    with pytest.raises(ValueError, match="無法安全區分範本與參考文件"):
        _prepare_chat(tmp_path, attachments=[
            {"name": first.name, "path": str(first), "role": "template"},
            {"name": second.name, "path": str(second), "role": "template"},
        ])


def test_multiple_explicit_templates_are_not_reclassified(tmp_path):
    first = tmp_path / "需求規格v1.docx"
    second = tmp_path / "系統設計v1.docx"
    _write_docx(first, "需求")
    _write_docx(second, "設計")

    prepared = _prepare_chat(tmp_path, attachments=[
        {
            "name": first.name, "path": str(first), "role": "template",
            "role_explicit": True,
        },
        {
            "name": second.name, "path": str(second), "role": "template",
            "role_explicit": True,
        },
    ])

    assert {item["name"] for item in prepared["docx_templates"]} == {
        first.name, second.name,
    }


def test_formal_template_body_is_section_scoped_instead_of_task_attachment(tmp_path):
    template = tmp_path / "輸出範本.docx"
    document = Document()
    document.add_heading("功能規格", level=1)
    document.add_paragraph("ONLY_ACTIVE_SECTION_TEMPLATE_TEXT")
    document.save(template)

    prepared = prepare_request_in_background(
        prompt="根據知識庫產製 Word",
        is_chat=False,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=[{
            "name": template.name,
            "path": str(template),
            "role": "template",
            "role_explicit": True,
        }],
        external_tool_context="",
        task_route={"task_type": "knowledge_document"},
        format_choice="Word 文件 (.docx)",
        knowledge_index=FakeKnowledgeIndex(),
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False,
    )

    request_text = str(prepared["request_messages"])
    assert "ONLY_ACTIVE_SECTION_TEMPLATE_TEXT" not in request_text
    assert "<template_structure_contract>" in request_text
    assert any(
        "ONLY_ACTIVE_SECTION_TEMPLATE_TEXT" in section.get("template_content", "")
        for section in prepared["docx_templates"][0]["sections"]
    )


def test_invalid_selected_word_template_fails_closed(tmp_path):
    invalid = tmp_path / "輸出範本.docx"
    invalid.write_bytes(b"this is not OOXML")

    with pytest.raises(ValueError, match="已停止正式 Word/PDF 產製"):
        _prepare_chat(tmp_path, attachments=[{
            "name": invalid.name,
            "path": str(invalid),
            "role": "template",
            "role_explicit": True,
        }])


def test_corrupt_or_mislabeled_pdf_conversion_source_fails_closed(tmp_path):
    invalid = tmp_path / "source.pdf"
    invalid.write_bytes(b"PK\x03\x04this is actually not a PDF")

    with pytest.raises(ValueError, match="必要文件附件或待轉換來源無法安全讀取"):
        _prepare_chat(tmp_path, prompt="轉成 Word", attachments=[{
            "name": invalid.name,
            "path": str(invalid),
            "role": "source",
            "role_explicit": True,
        }])


def test_request_rejects_aggregate_attachment_byte_budget(tmp_path, monkeypatch):
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_bytes(b"123456")
    second.write_bytes(b"abcdef")
    monkeypatch.setattr(request_preparation, "MAX_TOTAL_ATTACHMENT_BYTES", 10)

    with pytest.raises(AttachmentBudgetExceeded, match="整批"):
        _prepare_chat(tmp_path, attachments=[
            {"name": first.name, "path": str(first), "role": "reference"},
            {"name": second.name, "path": str(second), "role": "reference"},
        ])


def test_request_rejects_aggregate_extracted_text_budget(tmp_path, monkeypatch):
    source = tmp_path / "large.txt"
    source.write_text("一二三四五六七八九十", encoding="utf-8")
    monkeypatch.setattr(request_preparation, "MAX_EXTRACTED_TEXT_CHARS", 5)

    with pytest.raises(AttachmentBudgetExceeded, match="擷取文字"):
        _prepare_chat(tmp_path, attachments=[{
            "name": source.name, "path": str(source), "role": "reference",
        }])


def test_custom_agent_attachment_parsing_is_a_background_helper(tmp_path):
    source = tmp_path / "agent.txt"
    source.write_text("Agent 附件內容", encoding="utf-8")
    events = []

    prepared = prepare_agent_attachments_in_background(
        [source],
        report=lambda *args, **kwargs: events.append((args, kwargs)),
        cancelled=lambda: False,
    )

    assert "Agent 附件內容" in prepared["attachment_context"][0]
    assert events


def test_any_selected_reference_attachment_parse_failure_is_blocking(
    tmp_path, monkeypatch
):
    source = tmp_path / "reference.txt"
    source.write_text("content", encoding="utf-8")
    monkeypatch.setattr(
        request_preparation,
        "extract_text_from_bytes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("cannot parse")),
    )

    with pytest.raises(ValueError, match="reference.txt.*cannot parse"):
        _prepare_chat(tmp_path, attachments=[{
            "name": source.name, "path": str(source), "role": "reference",
        }])


def _prepare_formal_knowledge(tmp_path, knowledge, *, task_type="knowledge_answer"):
    return prepare_request_in_background(
        prompt="根據知識庫回答",
        is_chat=False,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=[],
        external_tool_context="",
        task_route={"task_type": task_type},
        format_choice="自動判斷",
        knowledge_index=knowledge,
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *_args, **_kwargs: None,
        cancelled=lambda: False,
    )


def test_formal_knowledge_blocks_refresh_read_or_extract_errors(tmp_path):
    class BrokenKnowledge(FakeKnowledgeIndex):
        def refresh(self, folder, **_kwargs):
            return {
                "errors": [{
                    "source": "broken.pdf", "stage": "extract", "error": "OCR failed",
                }],
                "files": 1,
                "chunks": 4,
            }

    with pytest.raises(ValueError, match="broken.pdf.*OCR failed"):
        _prepare_formal_knowledge(tmp_path, BrokenKnowledge())


def test_formal_knowledge_allows_embedding_degrade_when_lexical_results_exist(tmp_path):
    class EmbeddingDegraded(FakeKnowledgeIndex):
        def refresh(self, folder, **_kwargs):
            return {
                "errors": [{
                    "source": "kb.txt", "stage": "embedding", "error": "GPU busy",
                }],
                "files": 1,
                "chunks": 4,
            }

    prepared = _prepare_formal_knowledge(tmp_path, EmbeddingDegraded())

    assert any("GPU busy" in item for item in prepared["load_errors"])
    assert "BDBU 知識內容" in str(prepared["request_messages"])


def test_formal_knowledge_blocks_empty_retrieval(tmp_path):
    class EmptyKnowledge(FakeKnowledgeIndex):
        def search_many(self, queries, **_kwargs):
            return []

    with pytest.raises(ValueError, match="沒有取得任何可用片段"):
        _prepare_formal_knowledge(tmp_path, EmptyKnowledge())


def test_attachment_only_template_can_continue_when_knowledge_index_is_empty(tmp_path):
    class EmptyKnowledge(FakeKnowledgeIndex):
        def refresh(self, folder, **_kwargs):
            return {"errors": [], "files": 0, "chunks": 0}

        def search_many(self, queries, **_kwargs):
            return []

    prepared = _prepare_formal_knowledge(
        tmp_path, EmptyKnowledge(), task_type="template_document"
    )

    assert prepared["knowledge_chunks"] == []
