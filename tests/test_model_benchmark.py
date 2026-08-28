import json
from types import SimpleNamespace

import src.bdbu_agent.model_benchmark as model_benchmark
from src.bdbu_agent.model_benchmark import (
    BENCHMARK_CASES,
    BENCHMARK_SECTION_ID,
    BENCHMARK_SOURCE_ID,
    BENCHMARK_TABLE_ID,
    _evaluate_case,
    _json_ok,
    _percentile,
    benchmark_models,
)


def test_percentile_handles_empty_and_single_value():
    assert _percentile([], 0.95) is None
    assert _percentile([4.2], 0.95) == 4.2


def test_percentile_interpolates_sorted_latency_samples():
    assert _percentile([4, 1, 3, 2], 0.5) == 2.5
    assert round(_percentile([1, 2, 3, 4], 0.95), 3) == 3.85


def test_json_benchmark_requires_a_nonempty_v2_document_contract():
    assert _json_ok(
        '{"schema_version":2,"sections":[{"section_id":"SEC-1",'
        '"blocks":[{"type":"paragraph","text":"ok"}]}]}'
    )
    assert not _json_ok('{"sections":[]}')
    assert not _json_ok('{"schema_version":2,"sections":[]}')
    assert not _json_ok(
        '{"schema_version":2,"sections":[{"section_id":"SEC-1",'
        '"blocks":[{"type":"paragraph","text":""}]}]}'
    )


def _valid_document_ir():
    return {
        "schema_version": 2,
        "sections": [{
            "section_id": BENCHMARK_SECTION_ID,
            "title": "功能規格",
            "blocks": [
                {
                    "type": "paragraph",
                    "text": "系統應提供庫存預警與即時通知。",
                    "source_ids": [BENCHMARK_SOURCE_ID],
                },
                {
                    "type": "table",
                    "table_id": BENCHMARK_TABLE_ID,
                    "headers": ["requirement_id", "description"],
                    "rows": [["FR-001", "系統應提供庫存預警與即時通知"]],
                    "source_ids": [BENCHMARK_SOURCE_ID],
                },
            ],
        }],
    }


def test_case_evaluators_reject_prefix_redundancy_and_json_wrappers():
    exact_case = next(item for item in BENCHMARK_CASES if item["evaluator"] == "exact_line")
    list_case = next(item for item in BENCHMARK_CASES if item["evaluator"] == "three_lines")
    document_case = next(item for item in BENCHMARK_CASES if item["evaluator"] == "document_ir")

    assert _evaluate_case("BDBU測試：391", exact_case)["instruction_ok"] is True
    assert _evaluate_case("答案：BDBU測試：391", exact_case)["instruction_ok"] is False

    valid_lines = "\n".join((
        "BDBU-結構完整：章節與欄位齊全",
        "BDBU-來源可追溯：引用可查證",
        "BDBU-版面驗證：逐頁檢查",
    ))
    assert _evaluate_case(valid_lines, list_case)["instruction_ok"] is True
    duplicated = "\n".join((valid_lines.splitlines()[0], valid_lines.splitlines()[0], valid_lines.splitlines()[2]))
    duplicated_result = _evaluate_case(duplicated, list_case)
    assert duplicated_result["instruction_ok"] is False
    assert duplicated_result["quality_score"] < 1

    document_json = json.dumps(_valid_document_ir(), ensure_ascii=False)
    exact_result = _evaluate_case(document_json, document_case)
    fenced_result = _evaluate_case(f"```json\n{document_json}\n```", document_case)
    assert exact_result["instruction_ok"] is True
    assert exact_result["json_ok"] is True
    assert fenced_result["json_ok"] is True
    assert fenced_result["instruction_ok"] is False
    assert fenced_result["json_parse_mode"] == "fenced"
    assert fenced_result["quality_score"] < exact_result["quality_score"]

    extra_block = _valid_document_ir()
    extra_block["sections"][0]["blocks"].append({
        "type": "paragraph",
        "text": "另一段不應存在的內容。",
        "source_ids": [BENCHMARK_SOURCE_ID],
    })
    extra_result = _evaluate_case(json.dumps(extra_block, ensure_ascii=False), document_case)
    assert extra_result["block_count_ok"] is False
    assert extra_result["instruction_ok"] is False


def test_benchmark_records_native_json_schema_and_prompt_fallback(tmp_path, monkeypatch):
    calls = []
    document_json = json.dumps(_valid_document_ir(), ensure_ascii=False, separators=(",", ":"))
    valid_lines = "\n".join((
        "BDBU-結構完整：章節與欄位齊全",
        "BDBU-來源可追溯：引用可查證",
        "BDBU-版面驗證：逐頁檢查",
    ))

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(dict(kwargs))
            prompt = kwargs["messages"][0]["content"]
            if kwargs["model"] == "fallback" and "response_format" in kwargs:
                raise TypeError("response_format json_schema is unsupported")
            if "JSON Schema" in prompt:
                content = document_json
            elif "三行" in prompt:
                content = valid_lines
            else:
                content = "BDBU測試：391"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(model_benchmark, "OpenAI", lambda **_kwargs: fake_client)

    payload = benchmark_models(
        base_url="https://endpoint.example/v1",
        api_key="secret",
        models=["native", "fallback"],
        output_path=tmp_path / "benchmarks.json",
        repetitions=1,
    )

    assert payload["schema_version"] == 2
    assert payload["base_url"] == "https://endpoint.example/v1"
    assert payload["benchmark_contract"] == "bdbu-document-workflow-v2"
    assert len(payload["document_schema_sha256"]) == 64
    assert payload["models"]["native"]["response_format_capability"] == "native"
    assert payload["models"]["fallback"]["response_format_capability"] == "prompt_fallback"
    assert payload["models"]["native"]["json_success_rate"] == 1.0
    assert payload["models"]["fallback"]["json_success_rate"] == 1.0
    assert payload["models"]["native"]["quality_score"] == 1.0
    assert payload["models"]["native"]["task_profiles"]["document"]["json_success_rate"] == 1.0
    assert payload["models"]["native"]["task_profiles"]["chat"]["instruction_success_rate"] == 1.0
    assert payload["models"]["native"]["task_profiles"]["aggregate"]["success_rate"] == 1.0
    assert any("response_format" in item for item in calls)
    compact_schema = json.dumps(
        model_benchmark.BENCHMARK_DOCUMENT_SCHEMA,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    native_schema_calls = [
        item for item in calls
        if item["model"] == "native" and "response_format" in item
    ]
    fallback_prompt_calls = [
        item for item in calls
        if item["model"] == "fallback" and "response_format" not in item
        and "JSON Schema" in item["messages"][0]["content"]
    ]
    assert native_schema_calls
    assert all(
        compact_schema not in item["messages"][0]["content"]
        for item in native_schema_calls
    )
    assert any(
        compact_schema in item["messages"][0]["content"]
        for item in fallback_prompt_calls
    )
    assert json.loads((tmp_path / "benchmarks.json").read_text(encoding="utf-8")) == payload


def test_failed_requests_do_not_make_an_unavailable_model_look_fast(tmp_path, monkeypatch):
    class FailedCompletions:
        def create(self, **_kwargs):
            raise ConnectionError("offline")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FailedCompletions())
    )
    monkeypatch.setattr(model_benchmark, "OpenAI", lambda **_kwargs: fake_client)

    payload = benchmark_models(
        base_url="https://endpoint.example/v1",
        api_key="secret",
        models=["offline"],
        output_path=tmp_path / "benchmarks.json",
        repetitions=1,
    )

    result = payload["models"]["offline"]
    assert result["success_rate"] == 0.0
    assert result["median_latency_seconds"] is None
    assert result["p95_latency_seconds"] is None


def test_benchmark_falls_back_when_gateway_rejects_an_unimplemented_schema_keyword(
    tmp_path, monkeypatch
):
    document_json = json.dumps(_valid_document_ir(), ensure_ascii=False)

    class GrammarLimitedCompletions:
        def create(self, **kwargs):
            if (
                "response_format" in kwargs
                and '"uniqueItems"' in json.dumps(kwargs["response_format"])
            ):
                raise TypeError('Grammar error: Unimplemented keys: ["uniqueItems"]')
            prompt = kwargs["messages"][0]["content"]
            if "JSON Schema" in prompt:
                content = document_json
            elif "三行" in prompt:
                content = "\n".join((
                    "BDBU-結構完整：章節與欄位齊全",
                    "BDBU-來源可追溯：引用可查證",
                    "BDBU-版面驗證：逐頁檢查",
                ))
            else:
                content = "BDBU測試：391"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=GrammarLimitedCompletions())
    )
    monkeypatch.setattr(model_benchmark, "OpenAI", lambda **_kwargs: fake_client)

    payload = benchmark_models(
        base_url="https://endpoint.example/v1",
        api_key="secret",
        models=["grammar-limited"],
        output_path=tmp_path / "benchmarks.json",
        repetitions=1,
    )

    result = payload["models"]["grammar-limited"]
    assert result["response_format_capability"] == "native_compatible"
    assert result["json_success_rate"] == 1.0
    assert result["response_format_compatible_schema_rate"] == 1.0
    assert result["constrained_json_schema_success_rate"] == 1.0
