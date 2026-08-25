import json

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
    assert schema["properties"]["sections"]["items"]["properties"]["section_id"]["enum"] == ["SEC-001"]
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

