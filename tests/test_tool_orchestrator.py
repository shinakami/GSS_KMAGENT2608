from pathlib import Path

import pytest
from src.bdbu_agent import tool_orchestrator

from src.bdbu_agent.tool_orchestrator import (
    ToolContext, available_tools, execute_tool, parse_tool_call, parse_tool_calls,
    redact_tool_arguments, tool_schemas,
)


def make_context(tmp_path: Path, *, full_access: bool = False, computer: bool = False) -> ToolContext:
    workspace = tmp_path / "workspace"
    kb_dir = tmp_path / "knowledge_base"
    workspace.mkdir()
    kb_dir.mkdir()
    return ToolContext(
        client=object(),
        model="test-model",
        reasoning_level="中",
        task="測試任務",
        workspace=workspace,
        kb_dir=kb_dir,
        knowledge_enabled=True,
        web_enabled=True,
        full_access=full_access,
        computer_use_enabled=computer,
        computer_use_max_steps=3,
        report=lambda _text: None,
        cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
    )


def test_parse_tool_call_supports_nested_json():
    call = parse_tool_call(
        '<<<TOOL_CALL>>>\n{"name":"write_text_file","arguments":{"path":"a.json","content":"{\\"a\\":1}"}}\n<<<END_TOOL_CALL>>>'
    )
    assert call == {
        "name": "write_text_file",
        "arguments": {"path": "a.json", "content": '{"a":1}'},
    }


def test_parse_parallel_tool_calls():
    calls = parse_tool_calls(
        '<<<TOOL_CALLS>>>[{"name":"read_file","arguments":{"path":"a.txt"}},'
        '{"name":"read_file","arguments":{"path":"b.txt"}}]<<<END_TOOL_CALLS>>>'
    )
    assert [call["arguments"]["path"] for call in calls] == ["a.txt", "b.txt"]


def test_permissions_gate_dangerous_tools(tmp_path):
    restricted = available_tools(make_context(tmp_path))
    assert "run_python" not in restricted
    assert "run_powershell" not in restricted
    assert "computer_use" not in restricted

    other_root = tmp_path / "elevated"
    other_root.mkdir()
    elevated_context = make_context(other_root, full_access=True, computer=True)
    elevated = available_tools(elevated_context)
    assert {"run_python", "run_powershell", "computer_use"} <= set(elevated)
    schemas = tool_schemas(elevated_context)
    assert all(item["function"]["strict"] is True for item in schemas)
    assert all(item["function"]["parameters"]["additionalProperties"] is False for item in schemas)


def test_agent_tool_allowlist_is_enforced_in_schema_and_execution(tmp_path):
    context = make_context(tmp_path, full_access=True, computer=True)
    context.allowed_tools = {"read_file", "create_file"}
    assert set(available_tools(context)) == {"read_file", "create_file"}
    assert {item["function"]["name"] for item in tool_schemas(context)} == {"read_file", "create_file"}
    with pytest.raises(PermissionError):
        execute_tool(context, "run_powershell", {"command": "Get-Date", "cwd": ".", "timeout": 10})


def test_restricted_context_cannot_escape_workspace(tmp_path):
    context = make_context(tmp_path)
    with pytest.raises((ValueError, PermissionError)):
        execute_tool(context, "write_text_file", {"path": "../outside.txt", "content": "blocked"})


def test_agent_knowledge_search_uses_job_snapshot_retrieval_mode(tmp_path, monkeypatch):
    context = make_context(tmp_path)
    context.knowledge_retrieval_mode = "shadow"
    captured = {}

    class FakeIndex:
        def refresh(self, *_args, **_kwargs):
            return {"status": "ready"}

        def search_many(self, _queries, **kwargs):
            captured.update(kwargs)
            return [{"source": "kb.txt", "text": "content"}]

    monkeypatch.setattr(tool_orchestrator, "shared_knowledge_index", lambda _path: FakeIndex())

    result = execute_tool(
        context, "knowledge_search", {"query": "query", "top_k": 4}
    )

    assert "content" in result
    assert captured["retrieval_mode"] == "shadow"
    assert captured["cancelled"] is context.cancelled


def test_create_file_saves_and_returns_download_artifact(tmp_path):
    context = make_context(tmp_path)
    result = execute_tool(
        context,
        "create_file",
        {"name": "result.md", "format": "md", "content": "# BDBU\n\n完成"},
    )
    assert "result.md" in result
    saved_text = (context.workspace / "outputs" / "result.md").read_text(encoding="utf-8").lstrip("\ufeff")
    assert saved_text.startswith("# BDBU")
    assert context.artifacts[0]["name"] == "result.md"
    assert context.trace[0]["tool"] == "create_file"
    assert context.trace[0]["arguments"]["content"]["redacted"] is True


def test_python_trace_does_not_persist_generated_source(tmp_path):
    context = make_context(tmp_path, full_access=True)
    context.request_approval = lambda _request: True
    execute_tool(context, "run_python", {"code": "secret_code = 1\nprint('ok')", "cwd": ".", "timeout": 10})
    traced = context.trace[0]["arguments"]["code"]
    assert traced["redacted"] is True
    assert "secret_code = 1" not in str(context.trace)


def test_python_approval_shows_exact_code_but_durable_trace_stays_redacted(tmp_path):
    context = make_context(tmp_path, full_access=True)
    requests = []
    context.request_approval = lambda request: requests.append(request) or True
    code = "message = 'review me'\nprint(message)"
    execute_tool(context, "run_python", {"code": code, "cwd": ".", "timeout": 10})

    assert requests[0]["preview"]["content"] == code
    assert requests[0]["preview"]["language"] == "python"
    assert requests[0]["arguments"]["code"]["redacted"] is True
    assert code not in str(context.trace)


def test_command_stdout_secret_is_not_retained_in_durable_trace(tmp_path):
    context = make_context(tmp_path, full_access=True)
    context.request_approval = lambda _request: True
    secret = "OUTPUT_SECRET_9281"
    execute_tool(
        context,
        "run_python",
        {"code": f"print('{secret}')", "cwd": ".", "timeout": 10},
    )
    assert secret not in str(context.trace)
    assert "stdout_sha256" in context.trace[0]["result"]


def test_computer_use_task_is_redacted_for_durable_audit():
    task = "open confidential customer 4815162342"
    redacted = redact_tool_arguments("computer_use", {"task": task, "max_steps": 8})
    assert task not in str(redacted)
    assert redacted["task"]["redacted"] is True


def test_path_change_after_approval_is_rejected(tmp_path, monkeypatch):
    context = make_context(tmp_path, full_access=True)
    approved = tmp_path / "approved.txt"
    changed = tmp_path / "changed.txt"
    approved.write_text("approved", encoding="utf-8")
    changed.write_text("changed", encoding="utf-8")
    requests = []
    context.request_approval = lambda request: requests.append(request) or True
    resolutions = iter([approved.resolve(), changed.resolve()])
    monkeypatch.setattr(
        tool_orchestrator,
        "_resolve",
        lambda *_args, **_kwargs: next(resolutions),
    )

    with pytest.raises(PermissionError, match="目標路徑已改變"):
        execute_tool(context, "read_file", {"path": str(approved)})
    assert requests[0]["canonical_target"] == str(approved.resolve())


def test_web_search_requires_new_approval_after_local_file_read(tmp_path):
    context = make_context(tmp_path)
    local_file = context.workspace / "private.txt"
    local_file.write_text("internal data", encoding="utf-8")
    assert "internal data" in execute_tool(
        context, "read_file", {"path": "private.txt"}
    )
    approvals = []
    context.request_approval = lambda request: approvals.append(request) or False

    with pytest.raises(PermissionError):
        execute_tool(context, "web_search", {"queries": ["public facts"]})

    assert approvals[0]["action"] == "web_search"
    assert "local" in approvals[0]["preview"]["data_egress"].casefold()
