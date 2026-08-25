import json

from src.bdbu_agent.model_router import AUTO_MODEL, select_model_for_task


def test_auto_model_router_prefers_json_reliability_for_documents(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps({"models": {
        "fast": {"median_latency_seconds": 1, "json_success_rate": 0.5, "quality_score": 0.7},
        "structured": {"median_latency_seconds": 3, "json_success_rate": 1.0, "quality_score": 0.9},
    }}), encoding="utf-8")
    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["fast", "structured"],
        {"task_type": "template_document"},
        benchmarks_path=path,
        structured_output=True,
    )
    assert selected == "structured"
    assert audit["mode"] == "automatic"


def test_manual_model_selection_is_never_overridden():
    selected, audit = select_model_for_task("model-b", ["model-a", "model-b"], {"task_type": "chat"})
    assert selected == "model-b"
    assert audit["mode"] == "manual"

