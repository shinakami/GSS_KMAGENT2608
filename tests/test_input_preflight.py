from src.bdbu_agent.input_preflight import fit_model_context, validate_model_context


def test_context_budgeter_drops_old_history_and_compacts_large_evidence():
    messages = [
        {"role": "system", "content": "STRUCTURAL CONTRACT MUST SURVIVE"},
        *(
            {"role": "assistant" if index % 2 else "user", "content": "old " + ("x" * 30_000)}
            for index in range(10)
        ),
        {
            "role": "user",
            "content": "<knowledge_base>" + ("藥品資料" * 80_000) + "</knowledge_base>\nLATEST REQUEST",
        },
    ]

    fitted, audit = fit_model_context(messages, max_tokens=20_000)

    assert audit["status"] == "compacted"
    assert audit["dropped_history_messages"] > 0
    assert "STRUCTURAL CONTRACT MUST SURVIVE" in fitted[0]["content"]
    assert "LATEST REQUEST" in fitted[-1]["content"]
    assert validate_model_context(fitted, max_tokens=20_000) <= 20_000


def test_context_budgeter_leaves_small_request_unchanged():
    messages = [{"role": "user", "content": "短問題"}]
    fitted, audit = fit_model_context(messages)
    assert fitted == messages
    assert audit["status"] == "unchanged"


def test_context_budgeter_keeps_whole_evidence_nodes_and_never_truncates_system_schema():
    schema = '{"type":"object","required":["sections"]}'
    nodes = "\n\n".join(
        f"### [K{index:012X}] source\n" + (f"完整片段{index}。" * 1200)
        for index in range(1, 7)
    )
    messages = [
        {"role": "system", "content": "JSON Schema: " + schema},
        {"role": "user", "content": f"<chapter_knowledge>\n{nodes}\n</chapter_knowledge>\n請產製"},
    ]

    fitted, audit = fit_model_context(messages, max_tokens=12_000)

    assert fitted[0]["content"] == "JSON Schema: " + schema
    assert "請產製" in fitted[-1]["content"]
    assert audit["omitted_evidence_units"] > 0
    for knowledge_id in audit["kept_evidence_ids"]:
        assert f"[{knowledge_id}]" in fitted[-1]["content"]
        assert "完整片段" in fitted[-1]["content"]


def test_context_budgeter_drops_tool_turn_as_one_bundle_and_keeps_latest_user_exactly():
    latest = "這是最新任務，不可刪改。"
    messages = [
        {"role": "system", "content": "tool contract"},
        {"role": "user", "content": "old task " + "x" * 20_000},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": "secret output " + "y" * 20_000},
        {"role": "assistant", "content": "old answer " + "z" * 20_000},
        {"role": "user", "content": latest},
    ]

    fitted, audit = fit_model_context(messages, max_tokens=2_000)

    assert [item["role"] for item in fitted] == ["system", "user"]
    assert fitted[-1]["content"] == latest
    assert audit["dropped_history_bundles"] == 1
    assert audit["dropped_history_messages"] == 4


def test_context_budgeter_fails_instead_of_truncating_latest_untagged_request():
    latest = "不可切斷的最新任務。" * 10_000

    try:
        fit_model_context([{"role": "user", "content": latest}], max_tokens=1_000)
    except ValueError as exc:
        assert "壓縮後仍預估" in str(exc)
    else:
        raise AssertionError("最新任務超出預算時應 fail closed")
