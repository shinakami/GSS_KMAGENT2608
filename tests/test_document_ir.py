from src.bdbu_agent.document_ir import (
    apply_document_layout_budget,
    DocumentBlock,
    DocumentIR,
    DocumentSection,
    canonical_document_text,
    document_ir_is_structurally_valid,
    document_ir_to_writer_text,
    document_ir_units,
    normalize_document_text,
    parse_document_ir,
    repair_document_ir_contract,
    validate_document_ir,
)


def test_layout_budget_compacts_paragraph_spacing_without_removing_content():
    document = DocumentIR(sections=[DocumentSection(
        "overview",
        blocks=[
            DocumentBlock("paragraph", text="第一段", source_ids=["K000000000001"]),
            DocumentBlock("paragraph", text="第二段", source_ids=["K000000000002"]),
            DocumentBlock("list_item", text="第三段", source_ids=["K000000000003"]),
            DocumentBlock("table", table_id="facts", headers=["項目"], rows=[["資料"]]),
            DocumentBlock("paragraph", text="第四段"),
        ],
    )])

    audit = apply_document_layout_budget(document, document_strategy="完整內容優先")
    text = document_ir_to_writer_text(document, ["facts"])

    assert audit["merged_blocks"] == 1
    assert audit["content_removed"] is False
    assert all(value in text for value in ["第一段", "第二段", "第三段", "第四段", "資料"])
    assert document.sections[0].blocks[1].source_ids == [
        "K000000000002", "K000000000003"
    ]
import pytest


def test_document_ir_preserves_inline_tables_and_uses_one_latex_normalizer():
    source = """[[SECTION:integration]]
風險分數 $\\ge 75$
|來源系統|介接方式|
|---|---|
|藥品追溯系統|DB Table View|
"""
    ir = parse_document_ir(
        source,
        expected_sections=[{"section_id": "integration", "title": "介接規格"}],
    )

    assert normalize_document_text(r"$\ge 75$") == "≥ 75"
    assert canonical_document_text(r"$\ge 75$") == canonical_document_text("≥ 75")
    assert ir.sections[0].blocks[1].type == "table"
    assert ir.sections[0].blocks[1].rows[0][1] == "DB Table View"
    assert "介接方式：DB Table View" in document_ir_to_writer_text(ir)
    assert any(item["canonical"] == "dbtableview" for item in document_ir_units(ir))


def test_document_ir_validates_expected_sections_and_contract_tables():
    source = """[[SECTION:requirements]]
[[TABLE:req_table]]
requirement_id | description
--- | ---
REQ-1 | 完整需求
[[END_TABLE]]
"""
    sections = [{"section_id": "requirements", "title": "需求"}]
    tables = [{"table_id": "req_table", "section_id": "requirements"}]
    ir = parse_document_ir(source, expected_sections=sections, allowed_tables=tables)

    assert validate_document_ir(ir, expected_section_ids=["requirements"])["status"] == "pass"
    serialized = document_ir_to_writer_text(ir, ["req_table"])
    assert "[[TABLE:req_table]]" in serialized
    assert "REQ-1 | 完整需求" in serialized


def test_document_ir_separates_structural_validity_from_recoverable_warnings():
    document = parse_document_ir(
        "[[SECTION:requirements]]\n需求內容",
        expected_sections=[{"section_id": "requirements", "title": "需求"}],
    )
    document.warnings.append({
        "code": "knowledge_grounding_needs_review",
        "severity": "warning",
    })

    audit = validate_document_ir(
        document,
        expected_sections=[{"section_id": "requirements", "title": "需求"}],
    )

    assert audit["status"] == "warning"
    assert audit["structurally_valid"] is True
    assert document_ir_is_structurally_valid(audit) is True


def test_document_ir_structural_helper_rejects_current_and_legacy_failures():
    assert document_ir_is_structurally_valid({
        "status": "failed",
        "structurally_valid": False,
        "missing_sections": ["requirements"],
    }) is False
    assert document_ir_is_structurally_valid({
        "status": "failed",
        "missing_sections": ["requirements"],
    }) is False
    assert document_ir_is_structurally_valid({"status": "failed"}) is False
    assert document_ir_is_structurally_valid({
        "status": "warning",
        "warnings": [{"code": "knowledge_grounding_needs_review"}],
    }) is True


def test_shared_normalizer_preserves_windows_paths_and_empty_citation_columns_are_not_required():
    assert normalize_document_text(r"C:\Users\BDBU\report.pdf") == r"C:\Users\BDBU\report.pdf"
    ir = parse_document_ir(
        "[[SECTION:data]]\n|資料類別|參考來源|\n|---|---|\n|藥品資料|[K123456789ABC]|"
    )
    units = [item["text"] for item in document_ir_units(ir)]
    assert "資料類別" in units
    assert "藥品資料" in units
    assert "參考來源" not in units


def test_contracted_table_field_ids_are_not_treated_as_delivered_word_text():
    document = DocumentIR(sections=[DocumentSection(
        "requirements", "需求", [DocumentBlock(
            "table", table_id="requirements_table",
            headers=["requirement_id", "description", "notes"],
            rows=[["REQ-001", "登入功能", "需記錄稽核軌跡"]],
        )],
    )])

    units = [item["text"] for item in document_ir_units(document)]

    assert "REQ-001" in units
    assert "登入功能" in units
    assert "requirement_id" not in units
    assert "description" not in units
    assert "notes" not in units


def test_document_ir_blocks_checkpoint_placeholders_and_missing_required_tables():
    ir = parse_document_ir(
        "[[SECTION:design]]\n本章內容產製未完成；已保留其他成功章節，可從本章檢查點重試。",
        expected_sections=[{"section_id": "design", "title": "系統設計"}],
    )

    audit = validate_document_ir(
        ir,
        expected_section_ids=["design"],
        required_table_ids=["design_table"],
    )

    assert audit["status"] == "failed"
    assert audit["severity"] == "blocking"
    assert audit["missing_sections"] == ["design"]
    assert audit["incomplete_sections"][0]["section_id"] == "design"
    assert audit["missing_required_tables"] == ["design_table"]


def test_document_ir_treats_all_blank_rows_as_empty_table():
    ir = parse_document_ir(
        "[[SECTION:req]]\n[[TABLE:req_table]]\n代碼 | 說明\n--- | ---\n | \n[[END_TABLE]]",
        expected_sections=["req"],
        allowed_tables=[{"table_id": "req_table", "section_id": "req"}],
    )

    audit = validate_document_ir(ir, required_table_ids=["req_table"])

    assert audit["status"] == "failed"
    assert audit["empty_tables"] == [{"section_id": "req", "table_id": "req_table"}]


def test_optional_table_placeholder_is_cleared_without_discarding_valid_row():
    contract = {
        "table_id": "functions",
        "section_id": "summary",
        "required": True,
        "fields": [
            {"field_id": "function_id", "required": False},
            {"field_id": "program_code", "required": False},
        ],
    }
    ir = DocumentIR(sections=[DocumentSection(
        "summary",
        blocks=[DocumentBlock(
            "table",
            table_id="functions",
            headers=["function_id", "program_code"],
            rows=[["DSS-01", "TBD"]],
        )],
    )])

    repaired = repair_document_ir_contract(ir, allowed_tables=[contract])
    audit = validate_document_ir(
        repaired,
        expected_sections=[{"section_id": "summary"}],
        allowed_tables=[contract],
    )

    assert repaired.sections[0].blocks[0].rows == [["DSS-01", ""]]
    assert audit["status"] != "failed"
    assert not audit["placeholder_cells"]


def test_heuristically_required_table_discloses_source_gap_instead_of_fake_values():
    contract = {
        "table_id": "weaknesses",
        "section_id": "security",
        "required": True,
        "fields": [
            {"field_id": "finding_id", "required": False},
            {"field_id": "result", "required": False},
        ],
    }
    ir = DocumentIR(sections=[DocumentSection(
        "security",
        blocks=[DocumentBlock(
            "table",
            table_id="weaknesses",
            headers=["finding_id", "result"],
            rows=[["(待填入)", "TBD"]],
        )],
    )])

    repaired = repair_document_ir_contract(ir, allowed_tables=[contract])
    audit = validate_document_ir(
        repaired,
        expected_sections=[{"section_id": "security"}],
        allowed_tables=[contract],
    )

    assert repaired.sections[0].blocks[0].rows == [["來源文件未提供此表格資料", ""]]
    assert repaired.sections[0].blocks[0].metadata["source_gap_disclosed"] is True
    assert audit["status"] == "warning"


def test_required_table_placeholder_is_a_structural_failure():
    contract = {
        "table_id": "risks",
        "section_id": "security",
        "required": True,
        "fields": [{"field_id": "risk_id", "required": True}],
    }
    ir = DocumentIR(sections=[DocumentSection(
        "security",
        blocks=[DocumentBlock(
            "table",
            table_id="risks",
            headers=["risk_id"],
            rows=[["(待填入)"]],
        )],
    )])

    before = validate_document_ir(
        ir,
        expected_sections=[{"section_id": "security"}],
        allowed_tables=[contract],
    )
    repair_document_ir_contract(ir, allowed_tables=[contract])
    after = validate_document_ir(
        ir,
        expected_sections=[{"section_id": "security"}],
        allowed_tables=[contract],
    )

    assert before["status"] == "failed"
    assert before["blank_required_fields"][0]["field_id"] == "risk_id"
    assert before["placeholder_cells"][0]["value"] == "(待填入)"
    assert ir.sections[0].blocks[0].rows == [["來源文件未提供此欄位資料"]]
    assert after["status"] == "warning"


def test_document_ir_contract_rejects_wrong_table_location_width_and_required_field():
    sections = [
        {"section_id": "requirements"},
        {"section_id": "security"},
    ]
    tables = [{
        "table_id": "req_table",
        "section_id": "requirements",
        "required": True,
        "fields": [{"field_id": "id"}, {"field_id": "description"}],
    }]
    ir = DocumentIR(sections=[
        DocumentSection(
            "requirements",
            blocks=[DocumentBlock("paragraph", text="需求說明")],
        ),
        DocumentSection(
            "security",
            blocks=[DocumentBlock(
                "table",
                table_id="req_table",
                headers=["id", "description"],
                rows=[["REQ-1"]],
            )],
        ),
    ])

    audit = validate_document_ir(
        ir,
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert audit["status"] == "failed"
    assert audit["misplaced_tables"][0]["actual_section_id"] == "security"
    assert audit["row_width_errors"][0]["actual"] == 1
    assert audit["blank_required_fields"][0]["field_id"] == "description"


def test_document_ir_contract_rejects_duplicate_ids_and_malformed_k_ids():
    ir = DocumentIR(sections=[
        DocumentSection("same", blocks=[DocumentBlock(
            "paragraph", block_id="BLKDUPLICATE", text="內容 [K123XYZ]", source_ids=["K123XYZ"]
        )]),
        DocumentSection("same", blocks=[DocumentBlock(
            "paragraph", block_id="BLKDUPLICATE", text="其他內容"
        )]),
    ])

    audit = validate_document_ir(ir, expected_sections=[{"section_id": "same"}])

    assert audit["status"] == "failed"
    assert audit["duplicate_section_ids"]
    assert audit["duplicate_block_ids"] == ["BLKDUPLICATE"]
    assert {item["source_id"] for item in audit["invalid_source_ids"]} == {"K123XYZ"}


def test_permanent_ids_use_exact_match_when_normalized_aliases_collide():
    sections = [
        {"section_id": "risk-section"},
        {"section_id": "risksection"},
    ]
    tables = [
        {"table_id": "risk-table", "section_id": "risk-section", "required": True},
        {"table_id": "risktable", "section_id": "risksection", "required": True},
    ]
    ir = parse_document_ir(
        "[[SECTION:risk-section]]\n"
        "[[TABLE:risk-table]]\nvalue | note\n--- | ---\nA | first\n[[END_TABLE]]\n"
        "[[SECTION:risksection]]\n"
        "[[TABLE:risktable]]\nvalue | note\n--- | ---\nB | second\n[[END_TABLE]]",
        expected_sections=sections,
        allowed_tables=tables,
    )

    audit = validate_document_ir(ir, expected_sections=sections, allowed_tables=tables)
    writer = document_ir_to_writer_text(ir, ["risk-table", "risktable"])

    assert audit["status"] == "pass"
    assert audit["duplicate_section_ids"] == []
    assert audit["duplicate_table_ids"] == []
    assert [section.section_id for section in ir.sections] == ["risk-section", "risksection"]
    assert "[[TABLE:risk-table]]" in writer
    assert "[[TABLE:risktable]]" in writer


def test_ambiguous_normalized_alias_is_rejected_instead_of_guessing_contract():
    with pytest.raises(ValueError, match="table ID alias is ambiguous"):
        parse_document_ir(
            "[[SECTION:document]]\n"
            "[[TABLE:risk_table]]\nvalue | note\n--- | ---\nA | B\n[[END_TABLE]]",
            expected_sections=[{"section_id": "document"}],
            allowed_tables=[
                {"table_id": "risk-table", "section_id": "document"},
                {"table_id": "risktable", "section_id": "document"},
            ],
        )


def test_unknown_table_is_locally_downgraded_without_failing_whole_document():
    document = DocumentIR(sections=[DocumentSection(
        "instructions",
        blocks=[DocumentBlock(
            "table", table_id="stale-table", headers=["項目", "說明"],
            rows=[["保留內容", "不能丟失"]],
        )],
    )])

    repaired = repair_document_ir_contract(document, allowed_tables=[])

    block = repaired.sections[0].blocks[0]
    assert block.type == "paragraph"
    assert "保留內容" in block.text
    assert repaired.warnings[-1]["code"] == "unknown_table_downgraded"
    assert validate_document_ir(
        repaired, expected_sections=[{"section_id": "instructions"}], allowed_tables=[]
    )["status"] != "failed"


def test_internal_knowledge_ids_are_detached_into_block_metadata():
    document = DocumentIR(sections=[DocumentSection(
        "overview",
        blocks=[DocumentBlock(
            "paragraph", text="需求來自知識庫 [K9DAD128C87FC]。"
        )],
    )])

    payload = document.to_dict()
    block = payload["sections"][0]["blocks"][0]

    assert "K9DAD128C87FC" not in block["text"]
    assert block["source_ids"] == ["K9DAD128C87FC"]
