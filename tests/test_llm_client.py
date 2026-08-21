from src.bdbu_agent.llm_client import behavior_instruction, create_completion


class _Completions:
    def __init__(self, reject_reasoning=False):
        self.reject_reasoning = reject_reasoning
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_reasoning and "reasoning_effort" in kwargs:
            raise TypeError("unexpected reasoning_effort")
        return kwargs


class _Client:
    def __init__(self, reject_reasoning=False):
        completions = _Completions(reject_reasoning)
        self.chat = type("Chat", (), {"completions": completions})()


def test_native_reasoning_parameter():
    client = _Client()
    result = create_completion(client, "高", model="test", messages=[])
    assert result["reasoning_effort"] == "high"


def test_reasoning_compatibility_retry():
    client = _Client(reject_reasoning=True)
    result = create_completion(client, "中", model="test", messages=[])
    assert "reasoning_effort" not in result
    assert len(client.chat.completions.calls) == 2


def test_behavior_instructions_exist():
    assert "快速" in behavior_instruction("快速", "低")
    assert "深入" in behavior_instruction("完整", "高")


def test_transient_connection_error_retries_before_succeeding(monkeypatch):
    monkeypatch.setattr("src.bdbu_agent.llm_client._wait_retry", lambda *_args: None)

    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise ConnectionError("Connection error")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://retry-test/v1",
        "chat": type("Chat", (), {"completions": FlakyCompletions()})(),
    })()
    result = create_completion(
        client, "中", model="primary", fallback_models=[], messages=[]
    )
    assert result["model"] == "primary"
    assert client.chat.completions.calls == 3


def test_unavailable_model_uses_configured_fallback():
    calls = []

    class FallbackCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "primary":
                raise ValueError("model not found")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://fallback-test/v1",
        "chat": type("Chat", (), {"completions": FallbackCompletions()})(),
    })()
    result = create_completion(
        client, "中", model="primary", fallback_models=["secondary"], messages=[]
    )
    assert result["model"] == "secondary"
    assert calls == ["primary", "secondary"]
