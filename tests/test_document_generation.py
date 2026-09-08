import json
import pytest

from src.bdbu_agent.document_generation import (
    adaptive_section_batches,
    document_ir_json_schema,
    parse_structured_document_ir,
    parse_structured_document_ir_sections,
    section_ir_transport_schema,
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


def test_batch_parser_preserves_valid_sibling_when_one_section_misses_required_table():
    sections = [
        {"section_id": "weakness", "title": "Weakness"},
        {"section_id": "backup", "title": "Backup"},
    ]
    tables = [{
        "table_id": "weakness_table",
        "section_id": "weakness",
        "required": True,
        "fields": [{"field_id": "finding", "required": True}],
    }]
    payload = {
        "schema_version": 2,
        "sections": [
            {
                "section_id": "weakness",
                "blocks": [{"type": "paragraph", "text": "Missing the required table."}],
            },
            {
                "section_id": "backup",
                "blocks": [{"type": "paragraph", "text": "Backup is performed daily."}],
            },
        ],
    }

    documents, errors = parse_structured_document_ir_sections(
        json.dumps(payload),
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert set(documents) == {"backup"}
    assert set(errors) == {"weakness"}
    assert "必填表格" in errors["weakness"]
    assert "'backup' was expected" not in errors["weakness"]


def test_parser_removes_only_empty_fields_from_the_wrong_block_type():
    sections = [{"section_id": "overview", "title": "Overview"}]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "overview",
            "blocks": [{
                "type": "paragraph",
                "text": "Complete paragraph.",
                "fields": [],
                "rows": [],
            }],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload), expected_sections=sections
    )

    assert document.sections[0].blocks[0].text == "Complete paragraph."
    repair = document.metadata["protocol_repairs"][-1]
    assert repair["kind"] == "empty_cross_type_fields_removed"
    assert repair["fields"] == "fields,rows"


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


def test_structured_payload_repairs_only_unique_contract_metadata():
    sections = [{"section_id": "SEC-001", "title": "系統安全設計"}]
    tables = [{
        "table_id": "security-controls",
        "title": "安全控制措施",
        "section_id": "SEC-001",
        "required": True,
        "fields": [
            {"field_id": "control_id", "title": "控制編號"},
            {"field_id": "description", "title": "控制說明"},
        ],
    }]
    content = json.dumps({
        "sections": [{
            "section_id": "系統安全設計",
            "blocks": [{
                "type": "table",
                "table_id": "安全控制措施",
                "headers": ["控制編號", "控制說明"],
                "rows": [{"控制編號": "SEC-01", "控制說明": "完整安全需求"}],
            }],
        }],
    }, ensure_ascii=False)

    document = parse_structured_document_ir(
        content,
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert document.schema_version == 2
    assert document.sections[0].section_id == "SEC-001"
    block = document.sections[0].blocks[0]
    assert block.table_id == "security-controls"
    assert block.headers == ["control_id", "description"]
    assert block.rows == [["SEC-01", "完整安全需求"]]
    assert {item["kind"] for item in document.metadata["protocol_repairs"]} == {
        "schema_version", "section_alias", "table_alias", "field_aliases", "table_row_objects",
    }


def test_structured_payload_does_not_guess_ambiguous_section_alias():
    sections = [
        {"section_id": "SEC-A", "title": "共同標題"},
        {"section_id": "SEC-B", "title": "共同標題"},
    ]
    content = json.dumps({
        "schema_version": 2,
        "sections": [{
            "section_id": "共同標題",
            "blocks": [{"type": "paragraph", "text": "內容"}],
        }],
    }, ensure_ascii=False)

    with pytest.raises(ValueError, match="JSON Schema validation failed"):
        parse_structured_document_ir(content, expected_sections=sections)


def test_transport_schema_avoids_fragile_local_gateway_keywords():
    schema = section_ir_transport_schema(
        [{"section_id": "SEC-001", "title": "需求"}],
        [{"table_id": "REQ-TABLE", "section_id": "SEC-001"}],
    )

    def keys(value):
        if isinstance(value, dict):
            for key, item in value.items():
                yield key
                yield from keys(item)
        elif isinstance(value, list):
            for item in value:
                yield from keys(item)

    schema_keys = set(keys(schema))
    assert "oneOf" not in schema_keys
    assert "prefixItems" not in schema_keys
    assert "uniqueItems" not in schema_keys
    assert schema["properties"]["sections"]["items"]["properties"]["section_id"]["enum"] == [
        "SEC-001"
    ]


def test_section_ir_normalizes_common_local_model_aliases_and_drops_extra_sections():
    sections = [{"section_id": "SEC-001", "title": "需求規格"}]
    tables = [{
        "table_id": "REQ-TABLE",
        "title": "需求表",
        "section_id": "SEC-001",
        "required": True,
        "fields": [
            {"field_id": "requirement_id", "title": "需求編號"},
            {"field_id": "description", "title": "說明"},
        ],
    }]
    payload = {
        "sections": [
            {
                "section_id": "需求規格",
                "blocks": [
                    {"type": "text", "content": "完整需求。"},
                    {
                        "type": "table",
                        "table_id": "需求表",
                        "fields": ["需求編號", "說明"],
                        "rows": [[1, "系統應支援查詢"]],
                    },
                ],
            },
            {
                "section_id": "UNREQUESTED",
                "blocks": [{"type": "paragraph", "text": "不得流入文件"}],
            },
        ]
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert [section.section_id for section in document.sections] == ["SEC-001"]
    assert document.sections[0].blocks[0].type == "paragraph"
    assert document.sections[0].blocks[0].text == "完整需求。"
    table = document.sections[0].blocks[1]
    assert table.headers == ["requirement_id", "description"]
    assert table.rows == [["1", "系統應支援查詢"]]
    repair_kinds = {item["kind"] for item in document.metadata["protocol_repairs"]}
    assert {
        "schema_version", "section_alias", "block_type", "block_content",
        "table_alias", "table_fields", "field_aliases", "unrequested_section_removed",
    } <= repair_kinds


def test_layout_table_not_in_writable_contract_is_removed_from_model_payload():
    sections = [{"section_id": "document", "title": "文件前置內容"}]
    tables = [{
        "table_id": "product-metadata",
        "section_id": "document",
        "required": True,
        "fields": [
            {"field_id": "product_code", "title": "產品代號"},
            {"field_id": "version", "title": "版本"},
        ],
    }]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "document",
            "blocks": [
                {
                    "type": "table", "table_id": "cover-layout",
                    "headers": [], "rows": [["專案名稱需求規格書"]],
                },
                {
                    "type": "table", "table_id": "product-metadata",
                    "headers": ["product_code", "version"],
                    "rows": [["BDBU", "1.0"]],
                },
            ],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert len(document.sections[0].blocks) == 1
    assert document.sections[0].blocks[0].table_id == "product-metadata"
    assert any(
        item["kind"] == "layout_table_echo_removed"
        for item in document.metadata["protocol_repairs"]
    )


def test_application_injects_missing_table_id_from_unique_header_contract():
    sections = [{"section_id": "document", "title": "文件前置內容"}]
    tables = [
        {
            "table_id": "product-metadata", "section_id": "document", "required": True,
            "fields": [
                {"field_id": "product_code", "title": "產品代號"},
                {"field_id": "version", "title": "版本"},
            ],
        },
        {
            "table_id": "revision-history", "section_id": "document", "required": False,
            "fields": [
                {"field_id": "revision", "title": "版次"},
                {"field_id": "date", "title": "發行日期"},
            ],
        },
    ]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "document",
            "blocks": [{
                "type": "table",
                "headers": ["產品代號", "版本"],
                "rows": [["BDBU", "1.0"]],
            }],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )

    table = document.sections[0].blocks[0]
    assert table.table_id == "product-metadata"
    assert table.headers == ["product_code", "version"]
    assert {item["kind"] for item in document.metadata["protocol_repairs"]} >= {
        "table_id", "field_aliases",
    }


def test_empty_optional_table_is_removed_and_invalid_citation_becomes_grounding_work():
    sections = [{"section_id": "overview", "title": "概述"}]
    tables = [{
        "table_id": "optional-table", "section_id": "overview", "required": False,
        "fields": [{"field_id": "note", "title": "備註"}],
    }]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "overview",
            "blocks": [
                {"type": "paragraph", "text": "完整內容 [K123]"},
                {
                    "type": "table", "table_id": "optional-table",
                    "headers": ["note"], "rows": [],
                },
            ],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False),
        expected_sections=sections,
        allowed_tables=tables,
    )

    assert len(document.sections[0].blocks) == 1
    assert document.sections[0].blocks[0].text == "完整內容"
    assert {item["kind"] for item in document.metadata["protocol_repairs"]} >= {
        "invalid_citations_removed", "empty_optional_table_removed",
    }


def test_formal_document_removes_only_leading_assistant_delivery_chatter():
    sections = [{"section_id": "overview", "title": "概述"}]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "overview",
            "blocks": [{
                "type": "paragraph",
                "text": (
                    "根據您提供的知識庫資料，我已為本章撰寫完整的 PDF 內容草稿。"
                    "由於您要求生成兩份 PDF，我將提供兩個版本："
                    "系統應整合藥品供應資料並提供風險預警。"
                ),
            }],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False), expected_sections=sections
    )

    assert document.sections[0].blocks[0].text == "系統應整合藥品供應資料並提供風險預警。"
    assert any(
        item["kind"] == "assistant_meta_removed"
        for item in document.metadata["protocol_repairs"]
    )


def test_formal_document_keeps_source_based_substantive_statement():
    sections = [{"section_id": "overview", "title": "概述"}]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "overview",
            "blocks": [{
                "type": "paragraph",
                "text": "根據您提供的資料，系統應每日監測藥品庫存。",
            }],
        }],
    }

    document = parse_structured_document_ir(
        json.dumps(payload, ensure_ascii=False), expected_sections=sections
    )

    assert document.sections[0].blocks[0].text == "根據您提供的資料，系統應每日監測藥品庫存。"


def test_schema_error_reports_exact_missing_field_without_dumping_payload():
    sections = [{"section_id": "requirements", "title": "需求"}]
    tables = [{
        "table_id": "requirements-table", "section_id": "requirements", "required": True,
        "fields": [{"field_id": "requirement_id", "title": "需求編號"}],
    }]
    payload = {
        "schema_version": 2,
        "sections": [{
            "section_id": "requirements",
            "blocks": [{
                "type": "table", "table_id": "requirements-table",
                "headers": ["requirement_id"],
            }],
        }],
    }

    with pytest.raises(ValueError) as raised:
        parse_structured_document_ir(
            json.dumps(payload, ensure_ascii=False),
            expected_sections=sections,
            allowed_tables=tables,
        )

    message = str(raised.value)
    assert "缺少必填欄位 rows" in message
    assert "requirements-table', 'headers'" not in message
