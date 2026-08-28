import pytest

from src.bdbu_agent.token_budget import budget_for_model


def test_token_budget_reserves_document_output_without_setting_api_cap(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_TOKENS", "65536")
    budget = budget_for_model("gemma-4-31b", document=True, structured=True)
    assert budget.context_window == 65536
    assert budget.reserved_output_tokens == 16384
    assert budget.max_input_tokens < 50000
    assert budget.max_input_tokens + budget.reserved_output_tokens < budget.context_window


def test_small_context_budget_never_overcommits_the_model_window(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_SMALL_MODEL", "8192")

    budget = budget_for_model("small-model", document=True, structured=True)

    assert budget.max_input_tokens > 0
    assert (
        budget.max_input_tokens
        + budget.reserved_output_tokens
        + budget.protocol_reserve_tokens
        + budget.safety_reserve_tokens
    ) <= budget.context_window


def test_explicit_output_limit_larger_than_remaining_context_is_rejected(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_SMALL_MODEL", "8192")

    with pytest.raises(ValueError, match="context window"):
        budget_for_model(
            "small-model",
            requested_output_tokens=100_000,
            document=True,
            structured=True,
        )
