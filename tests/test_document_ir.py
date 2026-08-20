from src.bdbu_agent.document_ir import (
    canonical_document_text,
    document_ir_to_writer_text,
    document_ir_units,
    normalize_document_text,
    parse_document_ir,
    validate_document_ir,
)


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


def test_shared_normalizer_preserves_windows_paths_and_empty_citation_columns_are_not_required():
    assert normalize_document_text(r"C:\Users\BDBU\report.pdf") == r"C:\Users\BDBU\report.pdf"
    ir = parse_document_ir(
        "[[SECTION:data]]\n|資料類別|參考來源|\n|---|---|\n|藥品資料|[K123456789ABC]|"
    )
    units = [item["text"] for item in document_ir_units(ir)]
    assert "資料類別" in units
    assert "藥品資料" in units
    assert "參考來源" not in units
