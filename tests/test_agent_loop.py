from pathlib import Path

from src.bdbu_agent import agent_loop
from src.bdbu_agent.tool_orchestrator import ToolContext


def test_agent_loop_executes_tool_then_returns_final(monkeypatch, tmp_path: Path):
    workspace = tmp_path / "workspace"
    kb_dir = tmp_path / "knowledge_base"
    workspace.mkdir()
    kb_dir.mkdir()
    responses = iter([
        '<<<TOOL_CALL>>>\n{"name":"create_file","arguments":{"name":"answer.md","format":"md","content":"完成內容"}}\n<<<END_TOOL_CALL>>>',
        "已建立 answer.md。",
    ])
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kwargs: next(responses))
    progress = []
    context = ToolContext(
        client=object(),
        model="test-model",
        reasoning_level="中",
        task="建立檔案",
        workspace=workspace,
        kb_dir=kb_dir,
        knowledge_enabled=False,
        web_enabled=False,
        full_access=False,
        computer_use_enabled=False,
        computer_use_max_steps=3,
        report=progress.append,
        cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
    )

    result = agent_loop.run_agent_loop(
        client=object(),
        model="test-model",
        reasoning_level="中",
        messages=[{"role": "user", "content": "建立檔案"}],
        temperature=0.0,
        context=context,
        max_rounds=4,
        report=progress.append,
        cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
    )

    assert result["content"] == "已建立 answer.md。"
    assert result["artifacts"][0]["name"] == "answer.md"
    assert result["tool_trace"][0]["tool"] == "create_file"
    assert (workspace / "outputs" / "answer.md").exists()


def test_agent_loop_repairs_uncited_web_claims(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("BDBU_QA_CONTENT_POLICY", "repair")
    workspace = tmp_path / "workspace"
    kb_dir = tmp_path / "knowledge_base"
    workspace.mkdir()
    kb_dir.mkdir()
    responses = iter([
        "BDBU 2026 年營收成長 20%。",
        "BDBU 2026 年營收成長 20%[S1]。",
    ])
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kwargs: next(responses))
    context = ToolContext(
        client=object(), model="test-model", reasoning_level="中", task="查營收",
        workspace=workspace, kb_dir=kb_dir, knowledge_enabled=False, web_enabled=True,
        full_access=False, computer_use_enabled=False, computer_use_max_steps=1,
        report=lambda _text: None, cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
        sources=[{
            "citation_id": 1,
            "title": "BDBU 年報",
            "url": "https://example.com/report",
            "snippet": "BDBU 2026 年營收成長 20%",
            "full_text": "BDBU 2026 年營收成長 20%。",
        }],
    )
    result = agent_loop.run_agent_loop(
        client=object(), model="test-model", reasoning_level="中",
        messages=[{"role": "user", "content": "查營收"}], temperature=0.0,
        context=context, max_rounds=2, report=lambda _text: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert "[S1]" in result["content"]
    assert result["citation_audit"]["supported_sentences"] == 1
    assert result["citation_audit"]["uncited_sentences"] == 0


def test_agent_loop_preserves_uncited_answer_by_default(monkeypatch, tmp_path: Path):
    workspace = tmp_path / "workspace"
    kb_dir = tmp_path / "knowledge_base"
    workspace.mkdir()
    kb_dir.mkdir()
    original = "完整的分析與結論，目前尚未附上引用。"
    monkeypatch.delenv("BDBU_QA_CONTENT_POLICY", raising=False)
    monkeypatch.setattr(agent_loop, "_stream_text", lambda **_kwargs: original)
    context = ToolContext(
        client=object(), model="test-model", reasoning_level="中", task="分析",
        workspace=workspace, kb_dir=kb_dir, knowledge_enabled=False, web_enabled=True,
        full_access=False, computer_use_enabled=False, computer_use_max_steps=1,
        report=lambda _text: None, cancelled=lambda: False,
        register_cancel_handler=lambda _handler: None,
        sources=[{
            "citation_id": 1, "title": "來源", "url": "https://example.com",
            "full_text": "可用來源內容。",
        }],
    )

    result = agent_loop.run_agent_loop(
        client=object(), model="test-model", reasoning_level="中",
        messages=[{"role": "user", "content": "分析"}], temperature=0.0,
        context=context, max_rounds=2, report=lambda _text: None,
        cancelled=lambda: False, register_cancel_handler=lambda _handler: None,
    )

    assert result["content"] == original
    assert result["citation_audit"]["content_policy"] == "preserve"
    assert result["citation_audit"]["status"] == "completed_with_unverified_claims"
