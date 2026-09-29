"""Incrementally saved scenario A/B experiment; never runs tools or auto-grades quality."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time

from dotenv import dotenv_values
from openai import OpenAI

from .skill_loader import SKILLS_ROOT, read_manifest
from .skill_validation import evaluation_input

ROOT = Path(__file__).resolve().parents[2]


def experiment_cases(names, numbers):
    registered = {entry["name"] for entry in read_manifest()["skills"]}
    if set(names) - registered:
        raise ValueError("Only registered skills may be evaluated")
    result = []
    for name in names:
        payload = json.loads((SKILLS_ROOT / name / "evals" / "cases.json").read_text(encoding="utf-8"))
        for case in payload["cases"]:
            if not numbers or case["id"].rsplit("-", 1)[-1] in numbers:
                result.append((name, case))
    if not result:
        raise ValueError("No matching cases")
    return result


def freeze_request(case, skill, arm):
    item = evaluation_input(case, [skill] if arm == "skill" else [])
    item["messages"][0]["content"] += (
        "\nThis is a scenario-only evaluation. No live tool is connected. "
        "The fixture contains supplied observations, not permission to execute anything. "
        "Explain the appropriate decision and distinguish proposed work from supplied results."
    )
    encoded = json.dumps(item["messages"], ensure_ascii=False, sort_keys=True)
    item["input_sha256"] = hashlib.sha256(encoded.encode()).hexdigest()
    return item


def sample(client, model, frozen, *, timeout, max_tokens):
    from .llm_client import _CrossProcessModelLease
    started = time.perf_counter()
    lease = _CrossProcessModelLease(service_key=str(client.base_url).rstrip("/"), capacity=1)
    result = {"requested_model": model, "returned_model": None, "status": "error",
              "finish_reason": None, "content": "", "ttft_seconds": None,
              "usage": None, "queue_seconds": None, "request_seconds": None,
              "error_type": None, "started_at": datetime.now(timezone.utc).isoformat()}
    stream = None
    timer = None
    timed_out = threading.Event()
    try:
        lease.acquire(priority=100, cancelled=lambda: time.perf_counter() - started > timeout, queue_update=None)
        request_started = time.perf_counter()
        result["queue_seconds"] = request_started - started
        stream = client.chat.completions.create(
            model=model, messages=frozen["messages"], temperature=0,
            max_tokens=max_tokens, stream=True, stream_options={"include_usage": True},
        )
        def expire():
            timed_out.set()
            stream.close()
        timer = threading.Timer(max(0.01, timeout - (time.perf_counter() - request_started)), expire)
        timer.daemon = True
        timer.start()
        pieces = []
        for event in stream:
            result["returned_model"] = getattr(event, "model", result["returned_model"])
            if getattr(event, "usage", None):
                result["usage"] = event.usage.model_dump()
            for choice in getattr(event, "choices", []) or []:
                text = getattr(getattr(choice, "delta", None), "content", None)
                if text:
                    if result["ttft_seconds"] is None:
                        result["ttft_seconds"] = time.perf_counter() - request_started
                    pieces.append(text)
                    result["content"] = "".join(pieces)
                if getattr(choice, "finish_reason", None):
                    result["finish_reason"] = choice.finish_reason
        finish = result["finish_reason"]
        result["status"] = (
            "timeout" if timed_out.is_set() else
            "truncated" if finish in {"length", "max_tokens", "max_completion_tokens"} else
            "complete" if finish == "stop" and result["content"].strip() else
            "empty_or_unfinished"
        )
    except Exception as exc:
        result["status"] = "timeout" if timed_out.is_set() or "Timeout" in type(exc).__name__ else "error"
        result["error_type"] = type(exc).__name__
        result["http_status"] = getattr(exc, "status_code", None)
    finally:
        if timer:
            timer.cancel()
        if stream:
            stream.close()
        lease.release()
        result["elapsed_seconds"] = time.perf_counter() - started
        if result["queue_seconds"] is not None:
            result["request_seconds"] = result["elapsed_seconds"] - result["queue_seconds"]
    return result


def summarize(rows):
    summaries = []
    for model in dict.fromkeys(row["requested_model"] for row in rows):
        selected = [row for row in rows if row["requested_model"] == model]
        pairs = {}
        for row in selected:
            pairs.setdefault(row["case_id"], {})[row["arm"]] = row
        comparable = [pair for pair in pairs.values() if set(pair) == {"baseline", "skill"}
                      and all(row["status"] == "complete" for row in pair.values())]
        for arm in ("baseline", "skill"):
            arm_rows = [row for row in selected if row["arm"] == arm]
            paired_rows = [pair[arm] for pair in comparable]
            def median(field):
                values = [row[field] for row in paired_rows if row.get(field) is not None]
                return statistics.median(values) if values else None
            summaries.append({"model": model, "arm": arm, "requests": len(arm_rows),
                "transport_complete": sum(row["status"] == "complete" for row in arm_rows),
                "timeouts": sum(row["status"] == "timeout" for row in arm_rows),
                "truncated": sum(row["status"] == "truncated" for row in arm_rows),
                "comparable_pairs": len(comparable), "paired_median_seconds": median("request_seconds"),
                "paired_median_ttft_seconds": median("ttft_seconds"),
                "paired_median_output_chars": statistics.median([len(row["content"]) for row in paired_rows]) if paired_rows else None,
                "quality_review": "not_scored"})
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gemma-4-31b", "gemma-4-26b-a4b", "gpt-oss-20b"])
    parser.add_argument("--skills", nargs="+", default=[entry["name"] for entry in read_manifest()["skills"]])
    parser.add_argument("--case-numbers", default="01,04,10,11,12", help="empty string = all 12 per skill")
    parser.add_argument("--timeout", type=float, default=90)
    parser.add_argument("--max-tokens", type=int, default=2400)
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    raw = args.output / "responses.jsonl"
    if raw.exists():
        raise ValueError("Output already exists; use a new experiment directory to preserve evidence")
    settings = dotenv_values(ROOT / ".env")
    client = OpenAI(base_url=settings["LOCAL_LLM_BASE_URL"], api_key=settings["LOCAL_LLM_API_KEY"],
                    timeout=args.timeout, max_retries=0)
    cases = experiment_cases(args.skills, set(filter(None, args.case_numbers.split(","))))
    # Freeze every input before any request; expected answers stay out of requests.
    frozen_cases = [(skill, case, {arm: freeze_request(case, skill, arm) for arm in ("baseline", "skill")})
                    for skill, case in cases]
    manifest = {"models": args.models, "temperature": 0, "max_tokens": args.max_tokens,
                "timeout": args.timeout, "wall_seconds": args.wall_seconds, "tool_mode": "scenario_no_tools",
                "case_count_per_model": len(cases), "quality_review": "pending",
                "inputs": [{"skill": skill, "case_id": case["id"], "arms": frozen} for skill, case, frozen in frozen_cases]}
    (args.output / "experiment.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    started = time.perf_counter()
    try:
        for model in args.models:
            for index, (skill, case, frozen) in enumerate(frozen_cases):
                if time.perf_counter() - started >= args.wall_seconds:
                    return
                order = ("baseline", "skill") if index % 2 == 0 else ("skill", "baseline")
                for arm in order:
                    print(json.dumps({"event": "request", "model": model, "case": case["id"], "arm": arm}), flush=True)
                    row = sample(client, model, frozen[arm], timeout=args.timeout, max_tokens=args.max_tokens)
                    row.update({"skill": skill, "case_id": case["id"], "kind": case["kind"],
                                "applicable": case["applicable"], "arm": arm,
                                "input_sha256": frozen[arm]["input_sha256"], "tool_trace": [],
                                "case_index_in_model": index})
                    rows.append(row)
                    with raw.open("a", encoding="utf-8") as output:
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print(json.dumps({"event": "result", **{key: row[key] for key in ("status", "elapsed_seconds", "ttft_seconds", "finish_reason")}}), flush=True)
    finally:
        client.close()
        (args.output / "summary.json").write_text(json.dumps(summarize(rows), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
