import hashlib
import json
from datetime import datetime, timezone

from src.bdbu_agent.model_router import AUTO_MODEL, select_model_for_task
from src.bdbu_agent.model_benchmark import BENCHMARK_CONTRACT, BENCHMARK_DOCUMENT_SCHEMA


def _benchmark_payload(models, **overrides):
    schema_payload = json.dumps(
        BENCHMARK_DOCUMENT_SCHEMA, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark_contract": BENCHMARK_CONTRACT,
        "document_schema_sha256": hashlib.sha256(schema_payload.encode("utf-8")).hexdigest(),
        "models": models,
        **overrides,
    }


def test_auto_model_router_prefers_json_reliability_for_documents(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "fast": {"median_latency_seconds": 1, "json_success_rate": 0.5, "quality_score": 0.7, "success_rate": 1},
        "structured": {"median_latency_seconds": 3, "json_success_rate": 1.0, "quality_score": 0.9, "success_rate": 1},
    })), encoding="utf-8")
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
    assert audit["fallback_models"] == []


def test_router_balances_reliability_quality_and_p95_instead_of_lexicographic_choice(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "balanced": {
            "p95_latency_seconds": 4, "json_success_rate": 0.96,
            "quality_score": 0.92, "success_rate": 0.99,
        },
        "fragile": {
            "p95_latency_seconds": 90, "json_success_rate": 1.0,
            "quality_score": 0.70, "success_rate": 0.55,
        },
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL, ["balanced", "fragile"], {"task_type": "knowledge_document"},
        benchmarks_path=path, structured_output=True,
    )

    assert selected == "balanced"
    assert audit["scores"]["balanced"] > audit["scores"]["fragile"]


def test_router_ignores_benchmark_from_another_endpoint(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload(
        {"second": {"success_rate": 1, "quality_score": 1, "p95_latency_seconds": 1}},
        base_url="https://old.example/v1",
    )), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL, ["first", "second"], {"task_type": "chat"},
        benchmarks_path=path, base_url="https://current.example/v1",
    )

    assert selected == "first"
    assert audit["benchmark_status"] == "endpoint_mismatch"


def test_router_clamps_non_finite_metrics_and_rejects_unavailable_manual_model(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
            "unsafe": {"success_rate": float("nan"), "quality_score": float("inf"), "p95_latency_seconds": -1},
            "safe": {"success_rate": 0.9, "quality_score": 0.8, "p95_latency_seconds": 3},
        }
    )), encoding="utf-8")

    selected, _audit = select_model_for_task(
        AUTO_MODEL, ["unsafe", "safe"], {"task_type": "chat"}, benchmarks_path=path,
    )
    assert selected == "safe"

    try:
        select_model_for_task("missing", ["safe"], {"task_type": "chat"})
    except ValueError as exc:
        assert "不在目前可用清單" in str(exc)
    else:
        raise AssertionError("手動指定不存在的模型應被拒絕")


def test_router_uses_workload_specific_benchmark_profiles(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
            "chat-fast": {"task_profiles": {
                "chat": {
                    "p95_latency_seconds": 1, "quality_score": 1,
                    "success_rate": 1, "json_success_rate": 0,
                },
                "document": {
                    "p95_latency_seconds": 2, "quality_score": 0.2,
                    "success_rate": 1, "json_success_rate": 0,
                },
            }},
            "document-safe": {"task_profiles": {
                "chat": {
                    "p95_latency_seconds": 5, "quality_score": 0.8,
                    "success_rate": 1, "json_success_rate": 0,
                },
                "document": {
                    "p95_latency_seconds": 4, "quality_score": 1,
                    "success_rate": 1, "json_success_rate": 1,
                },
            }},
        }
    )), encoding="utf-8")

    chat_model, _ = select_model_for_task(
        AUTO_MODEL, ["chat-fast", "document-safe"], {"task_type": "chat"},
        benchmarks_path=path, structured_output=False,
    )
    document_model, _ = select_model_for_task(
        AUTO_MODEL, ["chat-fast", "document-safe"], {"task_type": "template_document"},
        benchmarks_path=path, structured_output=True,
    )

    assert chat_model == "chat-fast"
    assert document_model == "document-safe"


def test_router_rejects_stale_benchmark_contract_even_with_fresh_timestamp(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload(
        {"fast": {"success_rate": 1, "quality_score": 1, "p95_latency_seconds": 1}},
        benchmark_contract="older-document-contract",
    )), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["safe-default", "fast"],
        {"task_type": "knowledge_document"},
        benchmarks_path=path,
        structured_output=True,
    )

    assert selected == "safe-default"
    assert audit["benchmark_status"] == "contract_mismatch"
    assert audit["benchmarked_models"] == []


def test_zero_success_profile_is_rejected_in_favor_of_unmeasured_model(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "known-failed": {
            "success_rate": 0,
            "quality_score": 1,
            "p95_latency_seconds": 0.01,
        },
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["known-failed", "not-yet-measured"],
        {"task_type": "chat"},
        benchmarks_path=path,
    )

    assert selected == "not-yet-measured"
    assert audit["rejected_benchmark_profiles"] == ["known-failed"]


def test_document_router_prefers_native_schema_capability_over_prompt_fallback(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "fast-prompt-fallback": {
            "response_format_capability": "prompt_fallback",
            "task_profiles": {
                "document": {
                    "success_rate": 1,
                    "json_success_rate": 1,
                    "quality_score": 1,
                    "p95_latency_seconds": 1,
                    "constrained_json_schema_success_rate": 0,
                },
            },
        },
        "native-compatible": {
            "response_format_capability": "native_compatible",
            "task_profiles": {
                "document": {
                    "success_rate": 1,
                    "json_success_rate": 0.98,
                    "quality_score": 0.95,
                    "p95_latency_seconds": 4,
                    "constrained_json_schema_success_rate": 0.98,
                },
            },
        },
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["fast-prompt-fallback", "native-compatible"],
        {"task_type": "template_document"},
        benchmarks_path=path,
        structured_output=True,
    )

    assert selected == "native-compatible"
    assert audit["scores"]["native-compatible"] > audit["scores"]["fast-prompt-fallback"]


def test_explicit_document_workload_uses_document_profile_without_schema_mode(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "chat-specialist": {"task_profiles": {
            "chat": {"success_rate": 1, "quality_score": 1, "p95_latency_seconds": 1},
            "document": {"success_rate": 1, "quality_score": 0.1, "p95_latency_seconds": 1},
        }},
        "document-specialist": {"task_profiles": {
            "chat": {"success_rate": 1, "quality_score": 0.1, "p95_latency_seconds": 2},
            "document": {"success_rate": 1, "quality_score": 1, "p95_latency_seconds": 2},
        }},
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["chat-specialist", "document-specialist"],
        {"task_type": "conversation"},
        benchmarks_path=path,
        workload_profile="document",
        structured_output=False,
    )

    assert selected == "document-specialist"
    assert audit["workload_profile"] == "document"


def test_automatic_fallbacks_follow_route_score_and_exclude_failed_profiles(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "best": {"success_rate": 1, "quality_score": 1, "p95_latency_seconds": 1},
        "second": {"success_rate": 1, "quality_score": 0.8, "p95_latency_seconds": 2},
        "failed": {"success_rate": 0, "quality_score": 1, "p95_latency_seconds": 0.01},
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["failed", "second", "best", "unmeasured"],
        {"task_type": "conversation"},
        benchmarks_path=path,
        workload_profile="chat",
    )

    assert selected == "best"
    assert audit["fallback_models"] == ["second", "unmeasured"]


def test_structured_fallbacks_are_limited_to_schema_qualified_models(tmp_path):
    path = tmp_path / "benchmarks.json"
    path.write_text(json.dumps(_benchmark_payload({
        "native-best": {
            "response_format_capability": "native",
            "constrained_json_schema_success_rate": 1,
            "success_rate": 1, "json_success_rate": 1,
            "quality_score": 1, "p95_latency_seconds": 1,
        },
        "native-second": {
            "response_format_capability": "native_compatible",
            "constrained_json_schema_success_rate": 0.9,
            "success_rate": 1, "json_success_rate": 0.9,
            "quality_score": 0.8, "p95_latency_seconds": 2,
        },
        "prompt-only": {
            "response_format_capability": "prompt_fallback",
            "constrained_json_schema_success_rate": 0,
            "success_rate": 1, "json_success_rate": 1,
            "quality_score": 1, "p95_latency_seconds": 0.1,
        },
    })), encoding="utf-8")

    selected, audit = select_model_for_task(
        AUTO_MODEL,
        ["prompt-only", "native-second", "native-best", "unknown"],
        {"task_type": "template_document"},
        benchmarks_path=path,
        workload_profile="document",
        structured_output=True,
    )

    assert selected == "native-best"
    assert audit["fallback_models"] == ["native-second"]
    assert audit["schema_qualified_models"] == ["native-best", "native-second"]
