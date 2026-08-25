from src.bdbu_agent.token_budget import budget_for_model


def test_token_budget_reserves_document_output_without_setting_api_cap(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_TOKENS", "65536")
    budget = budget_for_model("gemma-4-31b", document=True, structured=True)
    assert budget.context_window == 65536
    assert budget.reserved_output_tokens == 16384
    assert budget.max_input_tokens < 50000
    assert budget.max_input_tokens + budget.reserved_output_tokens < budget.context_window

