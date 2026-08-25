"""Task-aware model selection backed by local benchmark results."""

from __future__ import annotations

import json
from pathlib import Path


AUTO_MODEL = "自動（任務路由）"


def load_benchmarks(path: Path | None) -> dict[str, dict]:
    if path is None or not Path(path).is_file():
        return {}
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value.get("models", {}) if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def select_model_for_task(
    selected_model: str,
    available_models: list[str],
    task_route: dict | None,
    *,
    benchmarks_path: Path | None = None,
    structured_output: bool = False,
) -> tuple[str, dict]:
    models = [item for item in available_models if item and item != AUTO_MODEL]
    if not models:
        raise ValueError("沒有可用模型")
    if selected_model != AUTO_MODEL:
        return selected_model, {"mode": "manual", "selected": selected_model, "reason": "使用者指定模型"}

    profiles = load_benchmarks(benchmarks_path)
    task_type = str((task_route or {}).get("task_type") or "chat")
    complex_task = task_type in {"template_document", "knowledge_document", "deep_research", "agent_task"}

    def score(model: str) -> tuple[float, float, float]:
        profile = profiles.get(model, {})
        latency = float(profile.get("median_latency_seconds") or profile.get("latency_seconds") or 9999)
        json_rate = float(profile.get("json_success_rate") or 0)
        quality = float(profile.get("quality_score") or 0)
        if structured_output:
            return json_rate, quality, -latency
        if complex_task:
            return quality, json_rate, -latency
        return -latency, quality, json_rate

    measured = [model for model in models if model in profiles]
    if measured:
        chosen = max(measured, key=score)
        reason = "依本機基準測試選擇結構遵循率／品質／延遲最合適的模型"
    else:
        # Conservative fallback until the administrator runs the benchmark.
        chosen = models[0]
        reason = "尚無基準資料，使用模型清單第一順位；執行 benchmark_models.py 後會自動依實測路由"
    return chosen, {
        "mode": "automatic",
        "selected": chosen,
        "task_type": task_type,
        "structured_output": structured_output,
        "benchmarked_models": measured,
        "reason": reason,
    }

