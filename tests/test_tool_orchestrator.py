from pathlib import Path

import pytest

from src.bdbu_agent.tool_orchestrator import ToolContext, available_tools, execute_tool, parse_tool_call, parse_tool_calls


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
    elevated = available_tools(make_context(other_root, full_access=True, computer=True))
    assert {"run_python", "run_powershell", "computer_use"} <= set(elevated)


def test_restricted_context_cannot_escape_workspace(tmp_path):
    context = make_context(tmp_path)
    with pytest.raises((ValueError, PermissionError)):
        execute_tool(context, "write_text_file", {"path": "../outside.txt", "content": "blocked"})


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
