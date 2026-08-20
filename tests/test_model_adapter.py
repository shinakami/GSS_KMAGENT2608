from types import SimpleNamespace

from src.bdbu_agent.model_adapter import capabilities_for_model, create_native_agent_turn


def test_local_model_capabilities_are_conservative(monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_NATIVE_TOOLS", raising=False)
    assert capabilities_for_model("gemma-4-31b", "https://local.example/v1").native_tool_calling is False
    assert capabilities_for_model("gpt-oss-20b", "https://local.example/v1").native_tool_calling is True


def test_native_agent_turn_preserves_tool_call_id():
    call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="read_file", arguments='{"path":"a.txt"}'),
    )
    message = SimpleNamespace(content=None, tool_calls=[call])

    class Completions:
        def create(self, **_kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        base_url="https://local.example/v1",
        chat=SimpleNamespace(completions=Completions()),
    )
    turn = create_native_agent_turn(
        client,
        "中",
        model="gpt-oss-20b",
        messages=[{"role": "user", "content": "read"}],
        tools=[],
        temperature=0.0,
    )
    assert turn.tool_calls == [{"id": "call-1", "name": "read_file", "arguments": {"path": "a.txt"}}]
    assert turn.assistant_message["tool_calls"][0]["id"] == "call-1"


def test_native_agent_turn_streams_tool_arguments_and_registers_cancel_handler():
    deltas = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(
                index=0, id="call-2",
                function=SimpleNamespace(name="read_file", arguments='{"path":'),
            )],
        ))]),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(
            content=None,
            tool_calls=[SimpleNamespace(
                index=0, id=None,
                function=SimpleNamespace(name=None, arguments='"b.txt"}'),
            )],
        ))]),
    ]

    class Stream:
        def __iter__(self):
            return iter(deltas)

        def close(self):
            pass

    class Completions:
        def create(self, **kwargs):
            assert kwargs["stream"] is True
            return Stream()

    client = SimpleNamespace(
        base_url="https://local.example/v1",
        chat=SimpleNamespace(completions=Completions()),
    )
    handlers = []
    turn = create_native_agent_turn(
        client,
        "中",
        model="gpt-oss-20b",
        messages=[{"role": "user", "content": "read"}],
        tools=[],
        temperature=0.0,
        cancelled=lambda: False,
        register_cancel_handler=handlers.append,
    )
    assert handlers
    assert turn.tool_calls[0]["arguments"] == {"path": "b.txt"}
