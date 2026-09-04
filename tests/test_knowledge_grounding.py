from src.bdbu_agent.knowledge_grounding import (
    audit_knowledge_grounding,
    knowledge_context,
    merge_knowledge_audits,
    reconcile_document_ir_sources,
)
from src.bdbu_agent.document_ir import DocumentBlock, DocumentIR, DocumentSection


def test_knowledge_context_and_paragraph_grounding_report():
    chunks = [{
        "knowledge_id": "K123456789ABC",
        "chunk_no": 0,
        "source": "policy.docx",
        "text": "藥品供應智慧監測系統必須提供低庫存預警與採購通知。",
    }]
    content = (
        "[[SECTION:inventory]]\n"
        "系統必須提供低庫存預警與採購通知。[K123456789ABC]\n"
        "這是一個沒有知識引用的額外事實。"
    )

    assert "[K123456789ABC] policy.docx" in knowledge_context(chunks)
    audit = audit_knowledge_grounding(content, chunks, ["inventory", "security"])

    assert audit["supported_claims"] == 1
    assert audit["uncited_claims"] == 1
    assert audit["covered_sections"] == ["inventory"]
    assert audit["missing_sections"] == ["security"]
    assert audit["coverage_ratio"] == 0.5
    assert audit["status"] == "needs_review"


def test_invalid_knowledge_citation_is_reported():
    chunks = [{
        "knowledge_id": "K123456789ABC", "chunk_no": 0,
        "source": "policy.docx", "text": "庫存預警",
    }]
    audit = audit_knowledge_grounding("虛構內容與錯誤來源。[KFFFFFFFFFFFF]", chunks)
    assert audit["invalid_citations"] == 1
    assert audit["status"] == "needs_review"


def test_document_ir_evidence_reconciliation_removes_hallucinated_ids_and_infers_clear_match():
    chunks = [
        {
            "knowledge_id": "KAAAAAAAAAAAA", "source": "inventory.docx",
            "text": "系統必須每日監測藥品庫存並提供低庫存預警。",
        },
        {
            "knowledge_id": "KBBBBBBBBBBBB", "source": "security.docx",
            "text": "系統必須記錄登入稽核軌跡。",
        },
    ]
    document = DocumentIR(sections=[DocumentSection("inventory", blocks=[
        DocumentBlock(
            "paragraph", block_id="BLK-INVALID", text="一般說明",
            source_ids=["KFFFFFFFFFFFF"],
        ),
        DocumentBlock(
            "paragraph", block_id="BLK-INFER",
            text="系統必須每日監測藥品庫存並提供低庫存預警。",
        ),
    ])])

    result = reconcile_document_ir_sources(
        document, chunks, allowed_ids=["KAAAAAAAAAAAA", "KBBBBBBBBBBBB"]
    )

    assert document.sections[0].blocks[0].source_ids == []
    assert document.sections[0].blocks[1].source_ids == ["KAAAAAAAAAAAA"]
    assert result["removed_out_of_scope"] == 1
    assert result["inferred_unambiguous"] == 1


def test_document_ir_evidence_reconciliation_does_not_guess_ambiguous_sources():
    chunks = [
        {"knowledge_id": "KAAAAAAAAAAAA", "source": "a", "text": "藥品庫存每日監測與預警"},
        {"knowledge_id": "KBBBBBBBBBBBB", "source": "b", "text": "藥品庫存每日監測與通知"},
    ]
    document = DocumentIR(sections=[DocumentSection("inventory", blocks=[
        DocumentBlock("paragraph", text="藥品庫存每日監測並進行預警通知。"),
    ])])

    result = reconcile_document_ir_sources(document, chunks)

    assert document.sections[0].blocks[0].source_ids == []
    assert result["inferred_unambiguous"] == 0


def test_chapter_grounding_audits_merge_after_file_citations_are_removed():
    chunks = [{
        "knowledge_id": "K123456789ABC", "chunk_no": 0,
        "source": "policy.docx", "text": "庫存預警與採購通知",
    }]
    inventory = audit_knowledge_grounding(
        "[[SECTION:inventory]]\n系統提供庫存預警與採購通知。[K123456789ABC]",
        chunks,
        ["inventory"],
    )

    merged = merge_knowledge_audits([inventory], chunks)

    assert merged["status"] == "pass"
    assert merged["covered_sections"] == ["inventory"]
    assert merged["cited_chunks"] == 1


def test_uncited_but_strongly_matching_claim_remains_reviewable_not_passed():
    chunks = [{
        "knowledge_id": "K123456789ABC", "chunk_no": 0,
        "source": "policy.docx",
        "text": "系統必須提供低庫存預警、採購通知與稽核紀錄。",
    }]

    audit = audit_knowledge_grounding(
        "[[SECTION:inventory]]\n系統必須提供低庫存預警與採購通知。",
        chunks,
        ["inventory"],
    )

    assert audit["status"] == "needs_review"
    assert audit["inferred_support_claims"] == 1
    assert audit["uncited_claims"] == 1
    assert audit["details"][0]["citation_mode"] == "inferred"
    assert audit["details"][0]["suggested_knowledge_id"] == "K123456789ABC"


def test_cited_claim_with_unsupported_number_is_weak_support():
    chunks = [{
        "knowledge_id": "K123456789ABC", "chunk_no": 0,
        "source": "policy.docx", "text": "系統回應時間應低於 5 秒。",
    }]

    audit = audit_knowledge_grounding(
        "系統回應時間應低於 1 秒。[K123456789ABC]", chunks
    )

    assert audit["status"] == "needs_review"
    assert audit["weak_support_claims"] == 1
    assert "1 秒" in audit["details"][0]["fact_mismatches"] or "1秒" in audit["details"][0]["fact_mismatches"]


def test_multiple_knowledge_ids_in_one_bracket_are_all_resolved():
    chunks = [
        {
            "knowledge_id": "KAAAAAAAAAAAA", "source": "a.docx",
            "text": "藥品庫存每日監測。",
        },
        {
            "knowledge_id": "KBBBBBBBBBBBB", "source": "b.docx",
            "text": "異常時發送採購通知。",
        },
    ]

    audit = audit_knowledge_grounding(
        "系統應每日監測藥品庫存，異常時發送採購通知。"
        "[KAAAAAAAAAAAA, KBBBBBBBBBBBB]",
        chunks,
    )

    assert audit["invalid_citations"] == 0
    assert audit["cited_chunks"] == 2
    assert audit["supported_claims"] == 1


def test_table_protocol_lines_and_headers_are_not_claims():
    chunks = [{
        "knowledge_id": "KAAAAAAAAAAAA", "source": "a.docx",
        "text": "功能編號 F01 為庫存預警。",
    }]
    content = (
        "[[SECTION:functions]]\n[[TABLE:features]]\n"
        "功能編號 | 功能說明\n--- | ---\n"
        "F01 | 庫存預警 [KAAAAAAAAAAAA]\n[[END_TABLE]]"
    )

    audit = audit_knowledge_grounding(content, chunks, ["functions"])

    assert audit["claim_units"] == 1
    assert audit["supported_claims"] == 1
    assert audit["status"] == "pass"


def test_chinese_adjacent_numbers_dates_and_codes_are_checked():
    chunks = [{
        "knowledge_id": "KAAAAAAAAAAAA", "source": "sla.docx",
        "text": "CP4111F03 規定回應時間低於5秒，期限為2026年12月31日。",
    }]

    audit = audit_knowledge_grounding(
        "CP4111F03 規定回應時間低於1秒，期限為2026年12月31日。[KAAAAAAAAAAAA]",
        chunks,
    )

    assert audit["weak_support_claims"] == 1
    assert "1秒" in audit["details"][0]["fact_mismatches"]
    assert "cp4111f03" not in audit["details"][0]["fact_mismatches"]
