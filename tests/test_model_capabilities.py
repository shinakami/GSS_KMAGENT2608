from src.bdbu_agent.model_capabilities import (
    capability_value,
    learn_context_window,
    observed_capabilities,
    record_capability,
)


def test_runtime_capability_observation_is_persistent(tmp_path, monkeypatch):
    monkeypatch.setenv("BDBU_MODEL_CAPABILITY_DB", str(tmp_path / "capabilities.sqlite3"))
    record_capability(
        "https://example.test/v1?secret=hidden", "model-a",
        "native_tool_calling", False, source="test",
    )
    values = observed_capabilities("https://example.test/v1", "model-a")
    assert values["native_tool_calling"]["value"] is False
    assert capability_value(
        "https://example.test/v1", "model-a", "native_tool_calling"
    ) is False


def test_context_window_is_learned_from_gateway_error(tmp_path, monkeypatch):
    monkeypatch.setenv("BDBU_MODEL_CAPABILITY_DB", str(tmp_path / "capabilities.sqlite3"))
    value = learn_context_window(
        "https://example.test/v1", "model-a",
        RuntimeError("request exceeds the available context size (65536 tokens)"),
    )
    assert value == 65536
    assert capability_value(
        "https://example.test/v1", "model-a", "context_window"
    ) == 65536
