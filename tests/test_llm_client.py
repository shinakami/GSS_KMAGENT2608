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
