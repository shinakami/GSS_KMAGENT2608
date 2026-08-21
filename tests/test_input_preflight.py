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
