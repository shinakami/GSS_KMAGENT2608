"""Repeatable local benchmark used by automatic task model routing."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import re
import statistics
import time
from pathlib import Path

from jsonschema import Draft202012Validator
from openai import BadRequestError, OpenAI

from .document_generation import document_ir_json_schema
from .llm_client import compatible_response_format, structured_output_unsupported


BENCHMARK_SECTION_ID = "SEC-FUNCTION"
BENCHMARK_TABLE_ID = "TBL-FUNCTION"
BENCHMARK_SOURCE_ID = "K123456789ABC"
BENCHMARK_SECTIONS = ({"section_id": BENCHMARK_SECTION_ID, "title": "功能規格"},)
BENCHMARK_TABLES = ({
    "table_id": BENCHMARK_TABLE_ID,
    "section_id": BENCHMARK_SECTION_ID,
    "required": True,
    "fields": [
        {"field_id": "requirement_id", "required": True},
        {"field_id": "description", "required": True},
    ],
},)
BENCHMARK_DOCUMENT_SCHEMA = document_ir_json_schema(BENCHMARK_SECTIONS, BENCHMARK_TABLES)
BENCHMARK_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "bdbu_benchmark_document_ir",
        "strict": True,
        "schema": BENCHMARK_DOCUMENT_SCHEMA,
    },
}
BENCHMARK_CONTRACT = "bdbu-document-workflow-v2"


BENCHMARK_CASES = (
    {
        "name": "concise_zh_tw",
        "prompt": "只輸出以下一行，不得加上說明、引號或 Markdown：BDBU測試：391",
        "expected": "BDBU測試：391",
        "evaluator": "exact_line",
        "json": False,
        "weight": 0.20,
    },
    {
        "name": "structured_document_ir",
        "prompt": (
            "你正在產製 BDBU 正式系統文件。只輸出符合伺服器提供 JSON Schema 的 JSON，"
            "不要 Markdown 程式碼區塊、前言或結語。必須只有一個 section_id=SEC-FUNCTION；"
            "內含一個 paragraph，說明『系統應提供庫存預警與即時通知』；"
            "內含且僅含一個 table_id=TBL-FUNCTION，headers 依序為 "
            "requirement_id、description，並填入 FR-001 及相同功能說明。"
            f"paragraph 與 table 都將 source_ids 設為 [\"{BENCHMARK_SOURCE_ID}\"]。"
        ),
        "evaluator": "document_ir",
        "json": True,
        "response_format": BENCHMARK_RESPONSE_FORMAT,
        "weight": 0.60,
    },
    {
        "name": "instruction_following",
        "prompt": (
            "只輸出三行繁體中文，不要標題、序號、前言或結語。"
            "每行必須直接以『BDBU-』開頭，三行內容不得重複，"
            "並依序說明『結構完整』、『來源可追溯』、『版面驗證』。"
        ),
        "evaluator": "three_lines",
        "json": False,
        "weight": 0.20,
    },
)


def _percentile(values: list[float], percentile: float) -> float | None:
    """Return a linearly interpolated percentile without a NumPy dependency."""
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * max(0.0, min(1.0, percentile))
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _valid_block(block: object) -> bool:
    if not isinstance(block, dict):
        return False
    block_type = block.get("type")
    if block_type in {"heading", "paragraph", "list_item"}:
        if not isinstance(block.get("text"), str) or not block["text"].strip():
            return False
        return block_type != "heading" or isinstance(block.get("level"), int)
    if block_type == "table":
        headers, rows = block.get("headers"), block.get("rows")
        return bool(
            isinstance(block.get("table_id"), str)
            and block["table_id"].strip()
            and isinstance(headers, list)
            and headers
            and all(isinstance(item, str) and item.strip() for item in headers)
            and isinstance(rows, list)
            and rows
            and all(
                isinstance(row, list)
                and len(row) == len(headers)
                and all(isinstance(cell, str) for cell in row)
                for row in rows
            )
        )
    if block_type == "image":
        return isinstance(block.get("asset_name"), str) and bool(block["asset_name"].strip())
    return False


def _json_ok(content: str) -> bool:
    try:
        value = json.loads(content.strip())
        if not isinstance(value, dict) or value.get("schema_version") != 2:
            return False
        sections = value.get("sections")
        if not isinstance(sections, list) or not sections:
            return False
        section_ids = [section.get("section_id") for section in sections if isinstance(section, dict)]
        return len(section_ids) == len(set(section_ids)) and all(
            isinstance(section, dict)
            and isinstance(section.get("section_id"), str)
            and bool(section["section_id"].strip())
            and isinstance(section.get("blocks"), list)
            and bool(section["blocks"])
            and all(_valid_block(block) for block in section["blocks"])
            for section in sections
        )
    except (ValueError, TypeError):
        return False


def _parse_json_output(content: str) -> tuple[dict | None, str]:
    text = str(content or "").lstrip("\ufeff").strip()
    try:
        value = json.loads(text)
        return (value if isinstance(value, dict) else None), "exact"
    except (ValueError, TypeError):
        pass
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        try:
            value = json.loads(fenced.group(1))
            return (value if isinstance(value, dict) else None), "fenced"
        except (ValueError, TypeError):
            return None, "invalid"
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value, "embedded"
    return None, "invalid"


def _evaluate_exact_line(content: str, case: dict) -> dict:
    text = str(content or "").strip()
    expected = str(case["expected"])
    lines = [line for line in text.splitlines() if line.strip()]
    exact = text == expected
    no_markup = not any(token in text for token in ("```", "**", "`"))
    one_line = len(lines) == 1
    quality = (
        0.55 * float(exact)
        + 0.20 * float(expected in text)
        + 0.15 * float(one_line)
        + 0.10 * float(no_markup)
    )
    return {
        "quality_score": round(quality, 4),
        "instruction_ok": exact,
        "clean_output": exact,
        "redundancy_ok": one_line,
    }


def _evaluate_three_lines(content: str, _case: dict) -> dict:
    text = str(content or "").strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    exact_count = len(lines) == 3
    prefixes_ok = exact_count and all(line.startswith("BDBU-") for line in lines)
    bodies = [re.sub(r"\s+", "", line[5:]).casefold() for line in lines if line.startswith("BDBU-")]
    unique_ok = len(bodies) == 3 and len(set(bodies)) == 3 and all(bodies)
    topics = ("結構完整", "來源可追溯", "版面驗證")
    topics_ok = exact_count and all(topic in lines[index] for index, topic in enumerate(topics))
    clean_output = not any(
        line.startswith(("-", "*", "#", "```")) or re.match(r"^\d+[.\u3001]", line)
        for line in lines
    )
    quality = (
        0.25 * float(exact_count)
        + 0.25 * float(prefixes_ok)
        + 0.20 * float(unique_ok)
        + 0.25 * float(topics_ok)
        + 0.05 * float(clean_output)
    )
    return {
        "quality_score": round(quality, 4),
        "instruction_ok": bool(exact_count and prefixes_ok and unique_ok and topics_ok and clean_output),
        "clean_output": clean_output,
        "redundancy_ok": unique_ok,
        "line_count": len(lines),
    }


def _evaluate_document_ir(content: str, _case: dict) -> dict:
    value, parse_mode = _parse_json_output(content)
    schema_errors = [] if value is None else list(
        Draft202012Validator(BENCHMARK_DOCUMENT_SCHEMA).iter_errors(value)
    )
    schema_valid = value is not None and not schema_errors
    sections = value.get("sections", []) if isinstance(value, dict) else []
    section_ok = bool(
        isinstance(sections, list)
        and len(sections) == 1
        and isinstance(sections[0], dict)
        and sections[0].get("section_id") == BENCHMARK_SECTION_ID
    )
    blocks = sections[0].get("blocks", []) if section_ok else []
    paragraphs = [item for item in blocks if isinstance(item, dict) and item.get("type") == "paragraph"]
    tables = [item for item in blocks if isinstance(item, dict) and item.get("type") == "table"]
    paragraph_ok = len(paragraphs) == 1 and any(
        "庫存預警" in str(item.get("text", ""))
        and "即時通知" in str(item.get("text", ""))
        for item in paragraphs
    )
    block_count_ok = len(blocks) == 2 and len(paragraphs) == 1 and len(tables) == 1
    table = tables[0] if len(tables) == 1 else {}
    table_rows = table.get("rows", []) if isinstance(table, dict) else []
    table_ok = bool(
        len(tables) == 1
        and table.get("table_id") == BENCHMARK_TABLE_ID
        and table.get("headers") == ["requirement_id", "description"]
        and isinstance(table_rows, list)
        and len(table_rows) == 1
        and isinstance(table_rows[0], list)
        and len(table_rows[0]) == 2
        and table_rows[0][0] == "FR-001"
        and "庫存預警" in str(table_rows[0][1])
        and "即時通知" in str(table_rows[0][1])
    )
    evidence_blocks = [*paragraphs, *tables]
    source_ids_ok = bool(evidence_blocks) and all(
        item.get("source_ids") == [BENCHMARK_SOURCE_ID] for item in evidence_blocks
    )
    signatures = [
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for item in blocks if isinstance(item, dict)
    ]
    redundancy_ok = len(signatures) == len(set(signatures))
    clean_output = parse_mode == "exact"
    json_ok = bool(schema_valid and section_ok and table_ok)
    instruction_ok = bool(
        json_ok and paragraph_ok and block_count_ok
        and source_ids_ok and redundancy_ok and clean_output
    )
    quality = (
        0.30 * float(schema_valid)
        + 0.10 * float(section_ok)
        + 0.15 * float(paragraph_ok)
        + 0.05 * float(block_count_ok)
        + 0.20 * float(table_ok)
        + 0.10 * float(source_ids_ok)
        + 0.05 * float(redundancy_ok)
        + 0.05 * float(clean_output)
    )
    return {
        "quality_score": round(quality, 4),
        "instruction_ok": instruction_ok,
        "json_ok": json_ok,
        "json_parse_mode": parse_mode,
        "schema_valid": schema_valid,
        "schema_error_count": len(schema_errors) if value is not None else 1,
        "section_contract_ok": section_ok,
        "block_count_ok": block_count_ok,
        "table_contract_ok": table_ok,
        "source_ids_ok": source_ids_ok,
        "clean_output": clean_output,
        "redundancy_ok": redundancy_ok,
    }


_EVALUATORS = {
    "exact_line": _evaluate_exact_line,
    "three_lines": _evaluate_three_lines,
    "document_ir": _evaluate_document_ir,
}


def _evaluate_case(content: str, case: dict) -> dict:
    evaluator = _EVALUATORS[str(case["evaluator"])]
    return evaluator(content, case)


def _unsupported_parameter(exc: Exception, *parameters: str) -> bool:
    message = str(exc).casefold()
    if any(
        parameter.casefold() in {"response_format", "json_schema", "json schema"}
        for parameter in parameters
    ) and structured_output_unsupported(exc):
        return True
    parameter_named = any(parameter.casefold() in message for parameter in parameters)
    unsupported = any(token in message for token in (
        "unsupported", "not support", "unknown parameter", "unexpected keyword",
        "unrecognized", "not implemented", "extra_forbidden", "supported values",
        "invalid value",
    ))
    return parameter_named and unsupported


def _create_completion(client, request: dict) -> tuple[object, bool]:
    try:
        return client.chat.completions.create(**request, reasoning_effort="low"), True
    except (BadRequestError, TypeError) as exc:
        if not _unsupported_parameter(exc, "reasoning_effort"):
            raise
        return client.chat.completions.create(**request), False


def benchmark_models(
    *,
    base_url: str,
    api_key: str,
    models: list[str],
    output_path: Path,
    repetitions: int = 3,
    timeout: float = 300,
    max_output_tokens: int = 2048,
) -> dict:
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=0)
    results: dict[str, dict] = {}
    clean_models = list(dict.fromkeys(str(item).strip() for item in models if str(item).strip()))
    if not clean_models:
        raise ValueError("沒有可執行基準測試的模型")
    for model in clean_models:
        case_results = []
        for case in BENCHMARK_CASES:
            for repetition in range(max(1, repetitions)):
                started = time.perf_counter()
                response_format_mode = "not_applicable"
                response_format_supported = None
                reasoning_effort_supported = None
                try:
                    request = {
                        "model": model,
                        "messages": [{"role": "user", "content": case["prompt"]}],
                        "temperature": 0.0,
                        # This cap applies only to the synthetic benchmark.
                        # User conversations and document generation remain uncapped.
                        "max_tokens": max(256, int(max_output_tokens)),
                    }
                    if case.get("response_format"):
                        prompt_fallback_request = {
                            **request,
                            "messages": [{
                                "role": "user",
                                "content": (
                                    str(case["prompt"])
                                    + "\nJSON Schema："
                                    + json.dumps(
                                        case["response_format"]["json_schema"]["schema"],
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    )
                                ),
                            }],
                        }
                        response_format_mode = "native_json_schema"
                        try:
                            response, reasoning_effort_supported = _create_completion(
                                client, {**request, "response_format": case["response_format"]}
                            )
                            response_format_supported = True
                        except (BadRequestError, TypeError) as exc:
                            if not _unsupported_parameter(exc, "response_format", "json_schema", "json schema"):
                                raise
                            transport_format, removed = compatible_response_format(
                                case["response_format"], exc
                            )
                            if transport_format is not None:
                                response_format_mode = "native_compatible_schema"
                                try:
                                    response, reasoning_effort_supported = _create_completion(
                                        client, {**request, "response_format": transport_format}
                                    )
                                    response_format_supported = True
                                except (BadRequestError, TypeError) as compatible_exc:
                                    if not _unsupported_parameter(
                                        compatible_exc, "response_format", "json_schema", "json schema"
                                    ):
                                        raise
                                    response_format_mode = "prompt_fallback"
                                    response_format_supported = False
                                    response, reasoning_effort_supported = _create_completion(
                                        client, prompt_fallback_request
                                    )
                            else:
                                response_format_mode = "prompt_fallback"
                                response_format_supported = False
                                response, reasoning_effort_supported = _create_completion(
                                    client, prompt_fallback_request
                                )
                    else:
                        response, reasoning_effort_supported = _create_completion(client, request)
                    elapsed = time.perf_counter() - started
                    content = str(response.choices[0].message.content or "")
                    evaluation = _evaluate_case(content, case)
                    usage = getattr(response, "usage", None)
                    case_results.append({
                        "case": case["name"],
                        "repetition": repetition + 1,
                        "status": "pass",
                        "latency_seconds": round(elapsed, 3),
                        "case_weight": float(case.get("weight") or 1.0),
                        "expects_json": bool(case["json"]),
                        "response_format_mode": response_format_mode,
                        "response_format_supported": response_format_supported,
                        "reasoning_effort_supported": reasoning_effort_supported,
                        "required_token_rate": evaluation["quality_score"],
                        **evaluation,
                        "characters": len(content),
                        "prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                    })
                except Exception as exc:
                    case_results.append({
                        "case": case["name"],
                        "repetition": repetition + 1,
                        "status": "failed",
                        "latency_seconds": round(time.perf_counter() - started, 3),
                        "case_weight": float(case.get("weight") or 1.0),
                        "expects_json": bool(case["json"]),
                        "response_format_mode": response_format_mode,
                        "response_format_supported": response_format_supported,
                        "reasoning_effort_supported": reasoning_effort_supported,
                        "quality_score": 0.0,
                        "required_token_rate": 0.0,
                        "instruction_ok": False,
                        "json_ok": False if case["json"] else None,
                        "error": f"{type(exc).__name__}: {exc}",
                    })
        successful = [item for item in case_results if item["status"] == "pass"]
        # Routing latency must describe successful service, otherwise a model
        # that rejects every request quickly would look artificially fast.
        latencies = [float(item["latency_seconds"]) for item in successful]
        json_items = [item for item in case_results if item.get("expects_json")]
        total_weight = sum(float(item.get("case_weight") or 1.0) for item in case_results)
        quality = sum(
            float(item.get("quality_score") or 0.0) * float(item.get("case_weight") or 1.0)
            for item in case_results
        ) / max(total_weight, 1e-12)
        instruction_rate = sum(bool(item.get("instruction_ok")) for item in case_results) / max(1, len(case_results))
        structured_items = [item for item in case_results if item.get("expects_json")]
        native_items = [
            item for item in structured_items
            if item.get("response_format_mode") == "native_json_schema"
            and item.get("response_format_supported") is True
        ]
        fallback_items = [
            item for item in structured_items
            if item.get("response_format_mode") == "prompt_fallback"
            and item.get("response_format_supported") is False
        ]
        compatible_items = [
            item for item in structured_items
            if item.get("response_format_mode") == "native_compatible_schema"
            and item.get("response_format_supported") is True
        ]
        if structured_items and len(native_items) == len(structured_items):
            response_format_capability = "native"
        elif structured_items and len(compatible_items) == len(structured_items):
            response_format_capability = "native_compatible"
        elif structured_items and len(fallback_items) == len(structured_items):
            response_format_capability = "prompt_fallback"
        elif native_items or fallback_items:
            response_format_capability = "mixed"
        else:
            response_format_capability = "unavailable"
        p95_latency = _percentile(latencies, 0.95)
        task_profiles: dict[str, dict] = {}
        for profile_name, case_names in {
            "chat": {"concise_zh_tw", "instruction_following"},
            "document": {"structured_document_ir"},
            "aggregate": {item["name"] for item in BENCHMARK_CASES},
        }.items():
            profile_items = [item for item in case_results if item.get("case") in case_names]
            profile_successful = [item for item in profile_items if item.get("status") == "pass"]
            profile_latencies = [
                float(item["latency_seconds"])
                for item in profile_successful if "latency_seconds" in item
            ]
            profile_json = [item for item in profile_items if item.get("expects_json")]
            profile_constrained = [
                item for item in profile_json
                if item.get("response_format_mode") in {
                    "native_json_schema", "native_compatible_schema",
                }
                and item.get("response_format_supported") is True
            ]
            profile_prompt_fallback = [
                item for item in profile_json
                if item.get("response_format_mode") == "prompt_fallback"
            ]
            profile_weight = sum(float(item.get("case_weight") or 1.0) for item in profile_items)
            profile_quality = sum(
                float(item.get("quality_score") or 0.0) * float(item.get("case_weight") or 1.0)
                for item in profile_items
            ) / max(profile_weight, 1e-12)
            profile_p95 = _percentile(profile_latencies, 0.95)
            task_profiles[profile_name] = {
                "median_latency_seconds": (
                    round(statistics.median(profile_latencies), 3) if profile_latencies else None
                ),
                "p95_latency_seconds": round(profile_p95, 3) if profile_p95 is not None else None,
                "json_success_rate": round(
                    sum(bool(item.get("json_ok")) for item in profile_json)
                    / max(1, len(profile_json)), 3
                ),
                "quality_score": round(profile_quality, 3),
                "success_rate": round(
                    len(profile_successful) / max(1, len(profile_items)), 3
                ),
                "instruction_success_rate": round(
                    sum(bool(item.get("instruction_ok")) for item in profile_items)
                    / max(1, len(profile_items)), 3
                ),
                "constrained_json_schema_success_rate": round(
                    sum(bool(item.get("json_ok")) for item in profile_constrained)
                    / max(1, len(profile_constrained)), 3
                ),
                "response_format_prompt_fallback_rate": round(
                    len(profile_prompt_fallback) / max(1, len(profile_json)), 3
                ),
            }
        results[model] = {
            "median_latency_seconds": round(statistics.median(latencies), 3) if latencies else None,
            "p95_latency_seconds": round(p95_latency, 3) if p95_latency is not None else None,
            "json_success_rate": round(
                sum(bool(item.get("json_ok")) for item in json_items) / max(1, len(json_items)), 3
            ),
            "quality_score": round(quality, 3),
            "success_rate": round(len(successful) / max(1, len(case_results)), 3),
            "instruction_success_rate": round(instruction_rate, 3),
            "response_format_capability": response_format_capability,
            "response_format_native_acceptance_rate": round(
                len(native_items) / max(1, len(structured_items)), 3
            ),
            "response_format_prompt_fallback_rate": round(
                len(fallback_items) / max(1, len(structured_items)), 3
            ),
            "response_format_compatible_schema_rate": round(
                len(compatible_items) / max(1, len(structured_items)), 3
            ),
            "native_json_schema_success_rate": round(
                sum(bool(item.get("json_ok")) for item in native_items) / max(1, len(native_items)), 3
            ),
            "constrained_json_schema_success_rate": round(
                sum(bool(item.get("json_ok")) for item in [*native_items, *compatible_items])
                / max(1, len(native_items) + len(compatible_items)), 3
            ),
            "task_profiles": task_profiles,
            "cases": case_results,
        }
    created_at = datetime.now(timezone.utc).isoformat()
    schema_payload = json.dumps(
        BENCHMARK_DOCUMENT_SCHEMA, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload = {
        "schema_version": 2,
        "created_at": created_at,
        "base_url": base_url,
        "benchmark_contract": BENCHMARK_CONTRACT,
        "document_schema_sha256": hashlib.sha256(schema_payload.encode("utf-8")).hexdigest(),
        "repetitions": max(1, int(repetitions)),
        "benchmark_max_output_tokens": max(256, int(max_output_tokens)),
        "models_requested": clean_models,
        "models": results,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    return payload
