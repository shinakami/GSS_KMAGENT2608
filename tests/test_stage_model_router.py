from src.bdbu_agent import stage_model_router


def test_stage_router_delegates_structured_policy_to_authoritative_router(monkeypatch, tmp_path):
    captured = {}

    def fake_select(selected, candidates, task_route, **kwargs):
        captured.update({
            "selected": selected,
            "candidates": candidates,
            "task_route": task_route,
            **kwargs,
        })
        return "gpt-oss-20b", {"reason": "measured"}

    monkeypatch.setattr(stage_model_router, "select_model_for_task", fake_select)
    route = stage_model_router.select_stage_model(
        "document_structure",
        "gemma-4-31b",
        ["gpt-oss-20b"],
        benchmark_path=tmp_path / "benchmark.json",
        base_url="https://model.example/v1",
    )

    assert route["model"] == "gpt-oss-20b"
    assert captured["structured_output"] is True
    assert captured["workload_profile"] == "document"
    assert captured["base_url"] == "https://model.example/v1"


def test_stage_router_honours_available_environment_override(monkeypatch):
    monkeypatch.setenv("BDBU_STAGE_MODEL_DOCUMENT_DRAFT", "gemma-4-26b-a4b")
    route = stage_model_router.select_stage_model(
        "document_draft",
        "gemma-4-31b",
        ["gemma-4-26b-a4b"],
    )
    assert route["model"] == "gemma-4-26b-a4b"
    assert route["reason"] == "stage environment override"


def test_stage_router_can_be_disabled(monkeypatch):
    monkeypatch.setenv("BDBU_STAGE_MODEL_ROUTING", "false")
    route = stage_model_router.select_stage_model(
        "document_structure",
        "gemma-4-31b",
        ["gpt-oss-20b"],
    )
    assert route["model"] == "gemma-4-31b"
