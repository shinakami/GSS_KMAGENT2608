"""Render the actual app in an isolated data root, without live model calls."""
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.e2e
def test_main_app_switches_all_modes_without_exception(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import dotenv
    import openai
    from src.bdbu_agent import model_keepalive

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "https://model.invalid/v1")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "gpt-oss-20b")
    monkeypatch.setattr(openai, "OpenAI", lambda **k: SimpleNamespace(
        models=SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id="gpt-oss-20b")]))
    ))
    monkeypatch.setattr(model_keepalive, "start_keepalive", lambda *a, **k: {
        "status": "ready", "last_latency": 0.01,
    })
    root = Path(__file__).resolve().parents[1]
    source = (root / "app.py").read_text(encoding="utf-8")
    source = source.replace("Path(__file__).parent", f"Path({str(tmp_path)!r})")
    app = AppTest.from_string(source).run(timeout=60)
    assert not app.exception
    for mode in ("📚 知識庫內容產製", "🧰 自訂 Agent 任務", "💬 一般聊天"):
        selector = next(item for item in app.radio if item.label == "使用模式")
        selector.set_value(mode).run(timeout=60)
        assert not app.exception, [item.message for item in app.exception]
        assert not any("缺少連線設定" in str(item.value) for item in app.error)
