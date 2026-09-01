"""Task-aware model selection backed by local benchmark results."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path


AUTO_MODEL = "自動（任務路由）"


def load_benchmarks(path: Path | None) -> dict[str, dict]:
    return load_benchmark_payload(path).get("models", {})


def load_benchmark_payload(path: Path | None) -> dict:
    if path is None or not Path(path).is_file():
        return {}
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) and isinstance(value.get("models"), dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _finite_number(value, default: float, *, minimum: float = 0.0, maximum: float | None = None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    parsed = max(minimum, parsed)
    return min(maximum, parsed) if maximum is not None else parsed


def _benchmark_profiles(payload: dict, base_url: str | None) -> tuple[dict[str, dict], str]:
    if not payload:
        return {}, "missing"
    try:
        schema_version = int(payload.get("schema_version") or 0)
    except (TypeError, ValueError, OverflowError):
        return {}, "unsupported_schema"
    if schema_version != 2:
        return {}, "unsupported_schema"
    expected_endpoint = str(base_url or "").strip().rstrip("/").casefold()
    measured_endpoint = str(payload.get("base_url") or "").strip().rstrip("/").casefold()
    if expected_endpoint and measured_endpoint != expected_endpoint:
        return {}, "endpoint_mismatch"
    created_at = str(payload.get("created_at") or "")
    try:
        created = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        max_age_days = max(1, int(os.getenv("BDBU_MODEL_BENCHMARK_MAX_AGE_DAYS", "30")))
        if datetime.now(timezone.utc) - created.astimezone(timezone.utc) > timedelta(days=max_age_days):
            return {}, "expired"
    except (TypeError, ValueError):
        return {}, "invalid_timestamp"
    # A fresh timestamp and matching URL are insufficient after the benchmark
    # workload/schema changes. Route only from measurements made against the
    # exact contract used by this build.
    from .model_benchmark import BENCHMARK_CONTRACT, BENCHMARK_DOCUMENT_SCHEMA

    expected_schema_hash = hashlib.sha256(json.dumps(
        BENCHMARK_DOCUMENT_SCHEMA,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    if str(payload.get("benchmark_contract") or "") != BENCHMARK_CONTRACT:
        return {}, "contract_mismatch"
    if str(payload.get("document_schema_sha256") or "") != expected_schema_hash:
        return {}, "contract_mismatch"
    return payload.get("models", {}), "valid"


def select_model_for_task(
    selected_model: str,
    available_models: list[str],
    task_route: dict | None,
    *,
    benchmarks_path: Path | None = None,
    workload_profile: str | None = None,
    structured_output: bool = False,
    base_url: str | None = None,
) -> tuple[str, dict]:
    models = [item for item in available_models if item and item != AUTO_MODEL]
    if not models:
        raise ValueError("沒有可用模型")
    if selected_model != AUTO_MODEL and selected_model not in models:
        raise ValueError(f"指定模型不在目前可用清單：{selected_model}")

    benchmark_payload = load_benchmark_payload(benchmarks_path)
    profiles, benchmark_status = _benchmark_profiles(benchmark_payload, base_url)
    task_type = str((task_route or {}).get("task_type") or "chat")
    requested_workload = str(workload_profile or "").strip().casefold()
    if requested_workload in {"chat", "document", "aggregate"}:
        active_workload = requested_workload
    elif task_type in {"template_document", "knowledge_document"}:
        active_workload = "document"
    elif task_type in {"deep_research", "code_task", "agent_task"}:
        active_workload = "aggregate"
    else:
        active_workload = "chat"
    complex_task = active_workload in {"document", "aggregate"}

    def routed_profile(model: str) -> dict:
        profile = profiles.get(model, {})
        if not isinstance(profile, dict):
            return {}
        task_profiles = profile.get("task_profiles")
        if isinstance(task_profiles, dict):
            selected = task_profiles.get(active_workload)
            if isinstance(selected, dict):
                # Capability metrics live at model level while latency/quality
                # live in the workload profile; preserve both.
                return {**profile, **selected}
        return profile

    benchmarked = [model for model in models if model in profiles]
    measured = [
        model for model in benchmarked
        if _finite_number(routed_profile(model).get("success_rate"), 0.0, maximum=1.0) > 0
        and _finite_number(
            routed_profile(model).get("p95_latency_seconds")
            or routed_profile(model).get("median_latency_seconds"),
            0.0,
        ) > 0
    ]
    rejected_profiles = [model for model in benchmarked if model not in measured]

    measured_latencies = [
        _finite_number(
            routed_profile(model).get("p95_latency_seconds")
            or routed_profile(model).get("median_latency_seconds"),
            9999.0,
        )
        for model in measured
    ]
    latency_floor = min(measured_latencies, default=0.0)
    latency_ceiling = max(measured_latencies, default=1.0)

    def score(model: str) -> float:
        profile = routed_profile(model)
        latency = _finite_number(
            profile.get("p95_latency_seconds")
            or profile.get("median_latency_seconds")
            or profile.get("latency_seconds")
            or 9999,
            9999.0,
        )
        json_rate = _finite_number(profile.get("json_success_rate"), 0.0, maximum=1.0)
        quality = _finite_number(profile.get("quality_score"), 0.0, maximum=1.0)
        success = _finite_number(profile.get("success_rate"), 0.0, maximum=1.0)
        if latency_ceiling <= latency_floor:
            latency_score = 1.0 if latency < 9999 else 0.0
        else:
            latency_score = 1.0 - min(1.0, max(0.0, (latency - latency_floor) / (latency_ceiling - latency_floor)))
        if structured_output:
            capability = str(profile.get("response_format_capability") or "").casefold()
            capability_score = {
                "native": 1.0,
                "native_compatible": 0.9,
                "mixed": 0.65,
                "prompt_fallback": 0.35,
            }.get(capability, 0.0)
            constrained = _finite_number(
                profile.get("constrained_json_schema_success_rate"),
                json_rate if capability in {"native", "native_compatible"} else 0.0,
                maximum=1.0,
            )
            return (
                0.28 * json_rate + 0.22 * quality + 0.18 * success
                + 0.17 * constrained + 0.10 * capability_score + 0.05 * latency_score
            )
        if complex_task:
            return 0.40 * quality + 0.25 * json_rate + 0.25 * success + 0.10 * latency_score
        return 0.45 * latency_score + 0.30 * success + 0.25 * quality

    def schema_qualified(model: str) -> bool:
        profile = routed_profile(model)
        capability = str(profile.get("response_format_capability") or "").casefold()
        constrained = _finite_number(
            profile.get("constrained_json_schema_success_rate"), 0.0, maximum=1.0
        )
        return bool(
            model in measured
            and capability in {"native", "native_compatible"}
            and constrained > 0
        )

    ranked_measured = sorted(measured, key=lambda model: (-score(model), models.index(model)))
    qualified_models = [model for model in ranked_measured if schema_qualified(model)]

    if selected_model != AUTO_MODEL:
        # Manual choice is authoritative. Never hide a failure by silently
        # replacing it with an environment-ordered model.
        return selected_model, {
            "mode": "manual",
            "selected": selected_model,
            "actual_model": selected_model,
            "fallback_models": [],
            "schema_qualified_models": qualified_models,
            "task_type": task_type,
            "workload_profile": active_workload,
            "structured_output": structured_output,
            "benchmark_status": benchmark_status,
            "reason": "使用者指定模型；失敗時不自動改用其他模型",
        }

    configured_document_models = [
        model for model in models if "gpt-oss-20b" in model.casefold()
    ]
    if active_workload == "document" and configured_document_models:
        # This is an explicit workflow policy, independent of prose/chat
        # benchmarks: gpt-oss owns DocumentIR structure and other models may
        # still be used by separate non-structural tasks.
        chosen = configured_document_models[0]
        reason = "文件結構固定使用 gpt-oss-20b；基準結果僅用於判斷後援與警告"
    elif measured:
        document_schema_models = [
            model for model in qualified_models
            if "gpt-oss-20b" in model.casefold()
        ]
        if active_workload == "document" and document_schema_models:
            # DocumentIR is the file pipeline's structural authority. Prefer
            # the locally benchmarked model that proved constrained-schema
            # acceptance instead of letting a prose-quality tie select a model
            # which can only imitate JSON through prompting.
            chosen = document_schema_models[0]
            reason = "文件結構固定優先使用通過本機 JSON Schema 基準的 gpt-oss-20b"
        else:
            selection_pool = qualified_models if structured_output and qualified_models else ranked_measured
            chosen = selection_pool[0]
            reason = "依本機基準測試選擇結構遵循率／品質／延遲最合適的模型"
    else:
        # Conservative fallback until the administrator runs the benchmark.
        unmeasured = [model for model in models if model not in profiles]
        chosen = (unmeasured or models)[0]
        reason = "尚無基準資料，使用模型清單第一順位；執行 benchmark_models.py 後會自動依實測路由"
    if structured_output:
        # Formal DocumentIR may only fail over to a model whose benchmark
        # proved native/compatible schema acceptance. An empty list is
        # intentional fail-closed behavior in create_completion.
        fallback_models = [model for model in qualified_models if model != chosen]
    else:
        unmeasured = [model for model in models if model not in profiles]
        fallback_models = [
            model for model in [*ranked_measured, *unmeasured]
            if model != chosen
        ]
    return chosen, {
        "mode": "automatic",
        "selected": chosen,
        "task_type": task_type,
        "workload_profile": active_workload,
        "structured_output": structured_output,
        "actual_model": chosen,
        "fallback_models": fallback_models,
        "schema_qualified_models": qualified_models,
        "structured_fallback_policy": (
            "schema_qualified_only" if structured_output else "not_applicable"
        ),
        "benchmarked_models": measured,
        "rejected_benchmark_profiles": rejected_profiles,
        "benchmark_status": benchmark_status,
        "scores": {model: round(score(model), 4) for model in measured},
        "reason": reason,
    }
