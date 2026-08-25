"""Repeatable local benchmark used by automatic task model routing."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import statistics
import time
from pathlib import Path

from openai import BadRequestError, OpenAI


BENCHMARK_CASES = (
    {
        "name": "concise_zh_tw",
        "prompt": "請使用繁體中文，只輸出一行：BDBU測試，17乘以23等於多少？",
        "required": ["BDBU", "391"],
        "json": False,
    },
    {
        "name": "structured_json",
        "prompt": (
            "只輸出 JSON，不要 Markdown："
            '{"schema_version":2,"sections":[{"section_id":"SEC-001",'
            '"blocks":[{"type":"paragraph","text":"測試內容"}]}]}'
        ),
        "required": ["SEC-001", "測試內容"],
        "json": True,
    },
    {
        "name": "instruction_following",
        "prompt": "以繁體中文列出三點，每點以『BDBU-』開頭，主題是資訊系統文件品質。",
        "required": ["BDBU-"],
        "json": False,
    },
)


def _json_ok(content: str) -> bool:
    try:
        value = json.loads(content.strip())
        return isinstance(value, dict) and isinstance(value.get("sections"), list)
    except (ValueError, TypeError):
        return False


def benchmark_models(
    *,
    base_url: str,
    api_key: str,
    models: list[str],
    output_path: Path,
    repetitions: int = 1,
    timeout: float = 300,
) -> dict:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    results: dict[str, dict] = {}
    for model in list(dict.fromkeys(models)):
        case_results = []
        for case in BENCHMARK_CASES:
            for repetition in range(max(1, repetitions)):
                started = time.perf_counter()
                try:
                    request = {
                        "model": model,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                        "temperature": 0.0,
                    }
                    try:
                        response = client.chat.completions.create(**request, reasoning_effort="low")
                    except (BadRequestError, TypeError) as exc:
                        if not any(
                            token in str(exc).casefold()
                            for token in ("reasoning_effort", "unsupported parameter", "unexpected keyword")
                        ):
                            raise
                        response = client.chat.completions.create(**request)
                    elapsed = time.perf_counter() - started
                    content = str(response.choices[0].message.content or "")
                    required_rate = sum(token in content for token in case["required"]) / len(case["required"])
                    json_ok = _json_ok(content) if case["json"] else None
                    case_results.append({
                        "case": case["name"],
                        "repetition": repetition + 1,
                        "status": "pass",
                        "latency_seconds": round(elapsed, 3),
                        "required_token_rate": round(required_rate, 3),
                        "json_ok": json_ok,
                        "characters": len(content),
                        "prompt_tokens": getattr(response.usage, "prompt_tokens", None),
                        "completion_tokens": getattr(response.usage, "completion_tokens", None),
                    })
                except Exception as exc:
                    case_results.append({
                        "case": case["name"],
                        "repetition": repetition + 1,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        successful = [item for item in case_results if item["status"] == "pass"]
        latencies = [float(item["latency_seconds"]) for item in successful]
        json_items = [item for item in successful if item.get("json_ok") is not None]
        quality = statistics.mean(item["required_token_rate"] for item in successful) if successful else 0.0
        results[model] = {
            "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
            "json_success_rate": round(
                sum(bool(item.get("json_ok")) for item in json_items) / max(1, len(json_items)), 3
            ),
            "quality_score": round(quality, 3),
            "success_rate": round(len(successful) / max(1, len(case_results)), 3),
            "cases": case_results,
        }
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "models": results,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    return payload
