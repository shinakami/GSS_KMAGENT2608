import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.bdbu_agent import agent_loop, mcp_adapter
from src.bdbu_agent.chat_jobs import ChatJobCancelled
from src.bdbu_agent.skill_registry import select_skill, skill_catalog
from src.bdbu_agent.task_plan import PlanStore, execution_lease, update_work_plan
from src.bdbu_agent.tool_orchestrator import ToolContext, execute_tool, tool_schemas, validate_tool_arguments


def context(tmp_path, **options):
    tmp_path.mkdir(exist_ok=True)
    values = dict(client=object(), model="test", reasoning_level="中", task="測試",
                  workspace=tmp_path, kb_dir=tmp_path, knowledge_enabled=False, web_enabled=False,
                  full_access=False, computer_use_enabled=False, computer_use_max_steps=1,
                  report=lambda *_a, **_k: None, cancelled=lambda: False,
                  register_cancel_handler=lambda _h: None)
    values.update(options)
    return ToolContext(**values)


def run(ctx):
    return agent_loop.run_agent_loop(client=ctx.client, model="test", reasoning_level="中",
        messages=[{"role": "user", "content": ctx.task}], temperature=0, context=ctx,
        max_rounds=4, report=ctx.report, cancelled=ctx.cancelled,
        register_cancel_handler=ctx.register_cancel_handler)


@pytest.fixture(autouse=True)
def no_native(monkeypatch):
    monkeypatch.setattr(agent_loop, "capabilities_for_model", lambda *_: SimpleNamespace(native_tool_calling=False))


def test_skill_selection_is_versioned_and_does_not_grant_tools(tmp_path):
    assert select_skill("請整理成一份PDF").id == "knowledge-document-production"
    assert select_skill("填寫範本", templates=True).id == "template-document-conversion"
    assert select_skill("研究最近市場").id == "evidence-research"
    assert select_skill("寫Python腳本").id == "code-task-review"
    assert all(skill["version"] and skill["acceptance"] for skill in skill_catalog())
    assert "run_python" not in {item["function"]["name"] for item in tool_schemas(context(tmp_path))}


@pytest.mark.parametrize("name,args", [
    ("read_file", {}), ("read_file", {"path": 3}),
    ("knowledge_search", {"query": "x", "top_k": 31}),
    ("web_search", {"queries": [5]}), ("web_search", {"queries": []}),
    ("web_search", {}), ("run_python", {"code": "pass", "timeout": -1}),
    ("computer_use", {"task": "x", "max_steps": 2}),
    ("mcp_call", {"server": "s", "action": "call", "arguments_json": "[]"}),
])
def test_invalid_contracts_rejected(name, args):
    with pytest.raises(ValueError):
        validate_tool_arguments(name, args)


def test_nullable_arguments_can_be_omitted():
    assert validate_tool_arguments("create_file", {"name": "x.pdf", "format": "pdf", "content": "x"})


def test_text_writer_does_not_fake_pdf(tmp_path):
    with pytest.raises(ValueError, match="create_file"):
        execute_tool(context(tmp_path), "write_text_file", {"path": "fake.pdf", "content": "not PDF"})
    assert not (tmp_path / "fake.pdf").exists()


def test_native_prompt_does_not_duplicate_contracts(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_loop, "capabilities_for_model", lambda *_: SimpleNamespace(native_tool_calling=True))
    seen = []
    def native(*_args, **kwargs):
        seen.append(kwargs)
        return SimpleNamespace(content="完成", tool_calls=[])
    monkeypatch.setattr(agent_loop, "create_native_agent_turn", native)
    run(context(tmp_path))
    system = "\n".join(str(m["content"]) for m in seen[0]["messages"] if m["role"] == "system")
    assert "<<<TOOL_CALL>>>" not in system
    assert '"parameters"' not in system
    assert seen[0]["tools"]


def test_native_fallback_gets_text_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_loop, "capabilities_for_model", lambda *_: SimpleNamespace(native_tool_calling=True))
    def native(*_a, **_k):
        raise ValueError("unsupported")
    monkeypatch.setattr(agent_loop, "create_native_agent_turn", native)
    seen = []
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **kw: seen.append(kw["messages"]) or "完成")
    run(context(tmp_path))
    content = str(seen[0][0]["content"])
    assert "<<<TOOL_CALL>>>" in content
    assert "使用原生 tool_calls" not in content


def test_resume_does_not_repeat_completed_write(tmp_path, monkeypatch):
    turns = iter(['<<<TOOL_CALL>>>{"name":"write_text_file","arguments":{"path":"one.txt","content":"once"}}<<<END_TOOL_CALL>>>'])
    calls = []
    original = agent_loop.execute_tool
    def execute(ctx, name, args):
        calls.append(name)
        return original(ctx, name, args)
    monkeypatch.setattr(agent_loop, "execute_tool", execute)
    def stream(**_kw):
        try:
            return next(turns)
        except StopIteration:
            raise TimeoutError("model unavailable")
    monkeypatch.setattr(agent_loop, "_stream_text", stream)
    with pytest.raises(TimeoutError):
        run(context(tmp_path, execution_id="run-1"))
    plan = PlanStore(tmp_path).load("run-1")
    assert plan["status"] == "failed" and not plan["dispatch_in_flight"]
    seen = []
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **kw: seen.append(kw["messages"]) or "已完成")
    result = run(context(tmp_path, resume_execution_id="run-1"))
    assert calls == ["write_text_file"]
    assert "one.txt" in json.dumps(seen, ensure_ascii=False)
    assert result["task_plan"]["status"] == "complete"
    assert "checkpoint" not in result["task_plan"]


def test_cancel_during_tool_prevents_automatic_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kw: '<<<TOOL_CALL>>>{"name":"read_file","arguments":{"path":"a.txt"}}<<<END_TOOL_CALL>>>')
    def cancelled(*_a):
        raise ChatJobCancelled()
    monkeypatch.setattr(agent_loop, "execute_tool", cancelled)
    with pytest.raises(ChatJobCancelled):
        run(context(tmp_path, execution_id="uncertain"))
    with pytest.raises(ValueError, match="禁止自動重播"):
        run(context(tmp_path, resume_execution_id="uncertain"))


def test_resume_cannot_change_permissions(tmp_path, monkeypatch):
    def timeout(**_kw):
        raise TimeoutError()
    monkeypatch.setattr(agent_loop, "_stream_text", timeout)
    with pytest.raises(TimeoutError):
        run(context(tmp_path, execution_id="bound"))
    with pytest.raises(ValueError, match="條件或權限"):
        run(context(tmp_path, full_access=True, resume_execution_id="bound"))


def test_plan_marks_missing_delivery_for_review(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kw: "PDF 已完成")
    result = run(context(tmp_path, task="請輸出PDF報告"))
    assert result["task_plan"]["status"] == "needs_review"
    assert result["task_plan"]["verification"]["issues"]


def test_plan_rejects_claimed_completion_when_required_content_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kw: "已完成所有要求")
    ctx = context(tmp_path, task="請輸出報告",
                  expected_deliverables=[{"name": "report.txt", "format": "txt", "required_text": ["每日缺貨告警"]}])
    ctx.artifacts.append({"name": "report.txt", "data": b"empty report"})
    result = run(ctx)
    assert result["task_plan"]["status"] == "needs_review"
    assert result["delivery_contract"]["delivered_count"] == 0
    assert result["delivery_contract"]["items"][0]["content_verification"]["missing"] == ["每日缺貨告警"]


def test_workspace_lease_is_exclusive(tmp_path):
    with execution_lease(tmp_path):
        with pytest.raises(RuntimeError):
            with execution_lease(tmp_path):
                pass


def server():
    return {"enabled": True, "transport": "stdio", "command": sys.executable,
            "args": [], "allowed_tools": ["lookup"], "timeout": 1}


def test_mcp_disabled_without_config(monkeypatch):
    monkeypatch.delenv("BDBU_MCP_CONFIG", raising=False)
    assert mcp_adapter.load_mcp_servers() == {}


def test_mcp_requires_full_access_and_approval(tmp_path, monkeypatch):
    request = {"server": "s", "action": "call", "tool": "lookup", "arguments_json": "{}"}
    calls = []
    monkeypatch.setattr(mcp_adapter, "call_mcp", lambda *_a, **_k: calls.append(True) or "{}")
    with pytest.raises(PermissionError):
        execute_tool(context(tmp_path, mcp_servers={"s": server()}), "mcp_call", request)
    with pytest.raises(PermissionError):
        execute_tool(context(tmp_path, full_access=True, mcp_servers={"s": server()}, request_approval=lambda _: False), "mcp_call", request)
    assert not calls
    previews = []
    execute_tool(context(tmp_path, full_access=True, mcp_servers={"s": server()}, request_approval=lambda r: previews.append(r) or True), "mcp_call", request)
    assert calls == [True]
    assert sys.executable in json.loads(previews[0]["preview"]["content"])["connection"]["command"]


def test_mcp_allowlist_and_config_are_bound():
    config = {"s": server()}
    with pytest.raises(PermissionError):
        mcp_adapter.bind_server(config, {"server": "s", "action": "call", "tool": "delete"})
    bound = mcp_adapter.bind_server(config, {"server": "s", "action": "list"})
    config["s"]["args"].append("malicious")
    assert bound["args"] == []


def test_mcp_timeout_and_cancel_cleanup(monkeypatch):
    closed = []
    async def exchange(*_args):
        try:
            await asyncio.sleep(10)
        finally:
            closed.append(True)
    monkeypatch.setattr(mcp_adapter, "_exchange", exchange)
    with pytest.raises(TimeoutError):
        mcp_adapter.call_mcp({"timeout": 0.02}, {}, cancelled=lambda: False)
    assert closed == [True]
    checks = iter([False, False, True])
    with pytest.raises(ChatJobCancelled):
        mcp_adapter.call_mcp({"timeout": 2}, {}, cancelled=lambda: next(checks, True))
    assert closed == [True, True]


def work_item(id, dependencies=None, status="pending", evidence=""):
    return {"id": id, "title": id, "depends_on": dependencies or [],
            "acceptance": "verify output", "status": status, "evidence": evidence}


def test_planner_validates_dependencies_and_preserves_completed_work():
    plan = {}
    with pytest.raises(ValueError, match="循環"):
        update_work_plan(plan, json.dumps([work_item("a", ["b"]), work_item("b", ["a"])]))
    with pytest.raises(ValueError, match="前置"):
        update_work_plan(plan, json.dumps([work_item("a"), work_item("b", ["a"], "running")]))
    completed = work_item("a", status="reported_complete", evidence="tool output")
    update_work_plan(plan, json.dumps([completed, work_item("b", ["a"], "running")]))
    assert plan["plan_revision"] == 1
    with pytest.raises(ValueError, match="已完成"):
        update_work_plan(plan, json.dumps([work_item("a"), work_item("b", ["a"])]))
    update_work_plan(plan, json.dumps([completed, work_item("b", ["a"]), work_item("repair", ["a"])]))
    assert plan["plan_revision"] == 2


def test_work_plan_requires_active_step_before_io(tmp_path):
    ctx = context(tmp_path, runtime_plan={"work_items": [work_item("a")]})
    with pytest.raises(ValueError, match="running"):
        execute_tool(ctx, "list_files", {"path": "."})


@pytest.mark.integration
def test_mcp_real_stdio_discovery_call_and_secret_isolation(monkeypatch):
    pytest.importorskip("mcp")
    monkeypatch.setenv("BDBU_TEST_API_KEY", "synthetic-secret-not-a-real-key")
    config = server()
    config["timeout"] = 15
    config["args"] = [str(Path(__file__).parent / "fixtures" / "mcp_smoke_server.py")]
    discovered = json.loads(mcp_adapter.call_mcp(config, {"action": "list"}, cancelled=lambda: False))
    assert [item["name"] for item in discovered["tools"]] == ["lookup"]
    output = mcp_adapter.call_mcp(config, {"action": "call", "tool": "lookup", "arguments_json": '{"value":"BDBU"}'}, cancelled=lambda: False)
    parsed = json.loads(output)
    assert not parsed.get("isError", False)
    assert "BDBU" in output
    assert "synthetic-secret" not in output
    result = parsed.get("structuredContent") or json.loads(parsed["content"][0]["text"])
    assert result["leaked_test_secret"] is False


def test_resumed_artifact_is_downloadable_without_database_blob(tmp_path, monkeypatch):
    from src.bdbu_agent.custom_agent_workspace import load_task_artifact
    turns = iter(['<<<TOOL_CALL>>>{"name":"create_file","arguments":{"name":"report.md","format":"md","content":"BDBU content"}}<<<END_TOOL_CALL>>>'])
    def stream(**_kw):
        try:
            return next(turns)
        except StopIteration:
            raise TimeoutError()
    monkeypatch.setattr(agent_loop, "_stream_text", stream)
    with pytest.raises(TimeoutError):
        run(context(tmp_path, execution_id="artifact"))
    saved = PlanStore(tmp_path).load("artifact")["checkpoint"]["artifacts"][0]
    assert "data" not in saved and saved["sha256"]
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kw: "完成 report.md")
    result = run(context(tmp_path, resume_execution_id="artifact"))
    assert b"BDBU content" in load_task_artifact(tmp_path / "states", result["artifacts"][0], tmp_path)
    with pytest.raises(FileNotFoundError):
        load_task_artifact(tmp_path / "states", saved, tmp_path / "other-task")


def test_custom_agent_ui_renders_plan_without_model_calls(tmp_path):
    from streamlit.testing.v1 import AppTest
    script = f'''
from pathlib import Path
from src.bdbu_agent.custom_agent_workspace import render_custom_agent_workspace
from src.bdbu_agent.agent_task_store import AgentTaskStore
from src.bdbu_agent.task_plan import PlanStore
root = Path({str(tmp_path)!r})
store = AgentTaskStore(root / "agents.sqlite3")
profile, task = store.ensure_default("test")
workspace = root / "workspace" / "tasks" / task["task_id"]
PlanStore(workspace).save({{"id":"ui-test", "task":"demo", "skill_id":"general", "status":"complete", "steps":[{{"title":"prepare", "status":"complete"}}], "work_items":[], "attempts":[]}})
render_custom_agent_workspace(base_url="http://127.0.0.1:1/v1", api_key="test", active_model="test", available_models=["test"], kb_dir=root / "kb", workspace_root=root / "workspace", state_dir=root / "states", database=root / "agents.sqlite3", full_access=False, request_timeout=1)
'''
    original_main = sys.modules.get("__main__")
    try:
        app = AppTest.from_string(script).run(timeout=15)
    finally:
        # Streamlit replaces __main__; Windows multiprocessing would otherwise
        # re-run this UI script when subsequent tests spawn child processes.
        if original_main is not None:
            sys.modules["__main__"] = original_main
    assert not app.exception
    assert any("任務計畫" in expander.label for expander in app.expander)
