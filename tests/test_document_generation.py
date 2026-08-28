import json
import pytest

from src.bdbu_agent.document_generation import (
    adaptive_section_batches,
    document_ir_json_schema,
    parse_structured_document_ir,
)


def test_adaptive_batches_group_simple_sections_and_isolate_table_heavy_section():
    sections = [
        {"section_id": f"s{index}", "title": f"Section {index}", "source": "heading", "tables": []}
        for index in range(6)
    ]
    sections.insert(3, {
        "section_id": "heavy",
        "title": "Heavy",
        "source": "content_control",
        "tables": [{"table_id": "t1", "fields": [{"field_id": f"f{i}"} for i in range(30)]}],
    })
    batches = adaptive_section_batches(sections, max_sections=5, target_complexity=12)
    assert any([item["section_id"] for item in batch] == ["heavy"] for batch in batches)
    assert sum(len(batch) for batch in batches) == len(sections)
    assert len(batches) < len(sections)


def test_json_document_ir_is_validated_and_gets_deterministic_block_ids():
    sections = [{"section_id": "SEC-001", "title": "Overview"}]
    schema = document_ir_json_schema(sections)
    section_schema = schema["properties"]["sections"]["items"]["oneOf"][0]
    assert section_schema["properties"]["section_id"]["const"] == "SEC-001"
    content = json.dumps({
        "schema_version": 2,
        "sections": [{
            "section_id": "SEC-001",
            "title": "Overview",
            "blocks": [{"type": "paragraph", "text": "完整內容。[K123456789ABC]"}],
        }],
    })
    document = parse_structured_document_ir(content, expected_sections=sections, allow_legacy_fallback=False)
    block = document.sections[0].blocks[0]
    assert block.block_id.startswith("BLK")
    assert block.source_ids == ["K123456789ABC"]
    assert document.metadata["model_protocol"] == "document-json-v2"
    assert document.schema_version == 2


def test_json_schema_enforces_required_table_fields_row_width_and_source_id_format():
    sections = [{"section_id": "requirements", "title": "需求", "tables": []}]
    tables = [{
        "table_id": "requirements_table",
        "section_id": "requirements",
        "required": True,
        "fields": [
            {"field_id": "requirement_id"},
            {"field_id": "description"},
        ],
    }]
    valid = {
        "schema_version": 2,
        "sections": [{
            "section_id": "requirements",
            "blocks": [{
                "type": "table",
                "table_id": "requirements_table",
                "headers": ["requirement_id", "description"],
                "rows": [["REQ-001", "完整需求"]],
                "source_ids": ["K123456789ABC"],
            }],
        }],
    }
    document = parse_structured_document_ir(
        json.dumps(valid, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )
    assert document.sections[0].blocks[0].rows[0][1] == "完整需求"

    invalid_width = json.loads(json.dumps(valid))
    invalid_width["sections"][0]["blocks"][0]["rows"] = [["REQ-001"]]
    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        parse_structured_document_ir(
            json.dumps(invalid_width), expected_sections=sections, allowed_tables=tables
        )

    invalid_source = json.loads(json.dumps(valid))
    invalid_source["sections"][0]["blocks"][0]["source_ids"] = ["K123"]
    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        parse_structured_document_ir(
            json.dumps(invalid_source), expected_sections=sections, allowed_tables=tables
        )


def test_json_schema_supports_legacy_table_without_compiled_fields():
    sections = [{"section_id": "legacy", "title": "舊版表格"}]
    tables = [{
        "table_id": "legacy_table",
        "section_id": "legacy",
        "required": True,
        "fields": [],
    }]

    schema = document_ir_json_schema(sections, tables)
    table_schema = (
        schema["properties"]["sections"]["items"]["oneOf"][0]
        ["properties"]["blocks"]["items"]["oneOf"][4]
    )
    assert "prefixItems" not in table_schema["properties"]["headers"]
    assert "prefixItems" not in table_schema["properties"]["rows"]["items"]

    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "legacy",
            "blocks": [{
                "type": "table",
                "table_id": "legacy_table",
                "headers": ["欄位A", "欄位B"],
                "rows": [["內容A", "內容B"]],
            }],
        }],
    }
    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )
    assert document.sections[0].blocks[0].headers == ["欄位A", "欄位B"]

    payload["sections"][0]["blocks"][0]["rows"] = [["只有一欄"]]
    with pytest.raises(ValueError, match="DocumentIR contract validation failed"):
        parse_structured_document_ir(
            json.dumps(payload, ensure_ascii=False),
            expected_sections=sections,
            allowed_tables=tables,
        )


def test_json_wrapper_repair_is_deterministic_and_markdown_fallback_is_forbidden():
    sections = [{"section_id": "overview", "title": "Overview"}]
    wrapped = "result follows:\n```json\n" + json.dumps({
        "document_ir": {
            "schema_version": 2,
            "sections": [{
                "section_id": "overview",
                "blocks": [{"type": "paragraph", "text": "complete"}],
            }],
        },
    }) + "\n```"
    document = parse_structured_document_ir(wrapped, expected_sections=sections)
    assert document.sections[0].section_id == "overview"

    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_structured_document_ir(
            "[[SECTION:overview]]\nlegacy Markdown body",
            expected_sections=sections,
            allow_legacy_fallback=True,
        )
