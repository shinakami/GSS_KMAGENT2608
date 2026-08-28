from src.bdbu_agent.input_normalizer import normalize_input_items, resolve_attachment_role


def test_attachment_roles_are_explicit_and_not_all_docx_become_templates():
    assert resolve_attachment_role(
        "knowledge.docx", selected="參考資料", task_type="template_document", prompt="依照附件排版"
    ) == "reference"
    assert resolve_attachment_role(
        "template.docx", selected="輸出範本", task_type="knowledge_document", prompt="分析"
    ) == "template"
    assert resolve_attachment_role(
        "knowledge.docx", task_type="knowledge_document", prompt="建立報告"
    ) == "reference"
    assert resolve_attachment_role(
        "原始文件.docx", task_type="template_document", prompt="請依照附件排版相同"
    ) == "template"


def test_normalized_input_persists_attachment_role_without_bytes():
    items = normalize_input_items(
        "建立文件", [{"name": "source.docx", "role": "source", "path": "safe/source.docx"}]
    )
    assert items[1].metadata["attachment_role"] == "source"
    assert items[1].metadata["path"] == "safe/source.docx"
    assert items[1].content is None


def test_strong_write_into_uploaded_spec_intent_is_a_template_even_if_router_is_generic():
    assert resolve_attachment_role(
        "CP4111F03-系統需求分析規格書v5.1.docx",
        task_type="knowledge_document",
        prompt="請幫我根據知識庫的內容寫入我上船的規格書輸出兩份PDF",
    ) == "template"


def test_pdf_template_is_explicitly_marked_content_rebuild_only():
    items = normalize_input_items(
        "轉成 Word 並保持相同排版",
        [{"name": "source.pdf", "role": "template", "path": "safe/source.pdf"}],
    )

    assert items[1].metadata["attachment_role"] == "template"
    assert items[1].metadata["template_capability"] == "content_rebuild_only"
