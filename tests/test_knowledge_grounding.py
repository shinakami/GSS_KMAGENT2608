from src.bdbu_agent.knowledge_grounding import (
    audit_knowledge_grounding,
    knowledge_context,
    merge_knowledge_audits,
)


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


def test_uncited_but_strongly_matching_claim_uses_local_inferred_support():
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

    assert audit["status"] == "pass"
    assert audit["inferred_support_claims"] == 1
    assert audit["uncited_claims"] == 0
    assert audit["details"][0]["citation_mode"] == "inferred"
