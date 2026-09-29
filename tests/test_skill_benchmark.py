import json

from src.bdbu_agent.skill_benchmark import freeze_request, summarize, experiment_cases


def test_benchmark_excludes_judge_answers_and_uses_same_fixture():
    case = {"user_prompt": "Review this evidence", "fixture_context": {"rows": 3},
            "expected": ["DO_NOT_LEAK"], "critical_failure": "DO_NOT_LEAK"}
    a = freeze_request(case, "evidence-research", "baseline")
    b = freeze_request(case, "evidence-research", "skill")
    assert a["messages"][1] == b["messages"][1]
    assert "DO_NOT_LEAK" not in json.dumps([a, b])
    assert "No live tool is connected" in a["messages"][0]["content"]
    assert "No live tool is connected" in b["messages"][0]["content"]


def test_latency_summary_uses_only_complete_pairs():
    rows = [
        {"requested_model": "m", "case_id": "1", "arm": "baseline", "status": "complete", "request_seconds": 2, "ttft_seconds": 1, "content": "x"},
        {"requested_model": "m", "case_id": "1", "arm": "skill", "status": "complete", "request_seconds": 4, "ttft_seconds": 2, "content": "xx"},
        {"requested_model": "m", "case_id": "2", "arm": "baseline", "status": "complete", "request_seconds": 100, "content": "x"},
        {"requested_model": "m", "case_id": "2", "arm": "skill", "status": "timeout", "request_seconds": 120, "content": ""},
    ]
    a, b = summarize(rows)
    assert a["paired_median_seconds"] == 2 and b["paired_median_seconds"] == 4
    assert a["comparable_pairs"] == b["comparable_pairs"] == 1
    assert b["timeouts"] == 1
    assert a["quality_review"] == "not_scored"


def test_case_selection_is_explicit():
    assert len(experiment_cases(["task-planning"], {"01", "04"})) == 2
