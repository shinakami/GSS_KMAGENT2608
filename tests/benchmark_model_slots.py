"""Opt-in, bounded live test for one versus two model-service slots.

Run only while the BDBU Agent is idle. No prompt or response text is saved.
The result is a recommendation, not an automatic production configuration.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import sys
import time

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bdbu_agent.llm_client import create_completion, service_key_for_base_url


def _endpoint_is_idle(base_url: str) -> bool:
    database = Path(os.getenv("BDBU_MODEL_QUEUE_DB") or ROOT / ".bdbu_data" / "model_queue.sqlite3")
    if not database.exists():
        return True
    key = service_key_for_base_url(base_url)
    now = time.time()
    with sqlite3.connect(database, timeout=5) as connection:
        leases = connection.execute(
            "SELECT COUNT(*) FROM model_service_leases WHERE service_key=? AND expires_at>?",
            (key, now),
        ).fetchone()[0]
        tickets = connection.execute(
            "SELECT COUNT(*) FROM model_queue_tickets WHERE service_key=? AND touched_at>?",
            (key, now - 30),
        ).fetchone()[0]
    return leases == 0 and tickets == 0


def _measure(client: OpenAI, model: str, *, timeout: float) -> dict:
    started = time.monotonic()
    first_text = None
    characters = 0
    stream = create_completion(
        client,
        "低",
        model=model,
        fallback_models=[],
        messages=[{
            "role": "user",
            "content": "請用繁體中文以兩句話說明文件版本控管的重要性。",
        }],
        max_tokens=128,
        stream=True,
        timeout=timeout,
        queue_slots=2,
    )
    try:
        for event in stream:
            for choice in getattr(event, "choices", None) or ():
                content = getattr(getattr(choice, "delta", None), "content", None)
                if content:
                    if first_text is None:
                        first_text = time.monotonic() - started
                    characters += len(str(content))
    finally:
        stream.close()
    return {
        "model": model,
        "total_seconds": round(time.monotonic() - started, 3),
        "first_text_seconds": round(first_text, 3) if first_text is not None else None,
        "output_characters": characters,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="First model; defaults to LOCAL_LLM_MODEL")
    parser.add_argument("--second-model", help="Optional second model on the same endpoint")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    load_dotenv(ROOT / ".env")
    base_url = os.environ["LOCAL_LLM_BASE_URL"]
    model = args.model or os.environ["LOCAL_LLM_MODEL"]
    models = [model, args.second_model or model]
    if not _endpoint_is_idle(base_url):
        print("Model endpoint has active or queued BDBU work; run this benchmark when it is idle.")
        return 2

    client = OpenAI(base_url=base_url, api_key=os.environ["LOCAL_LLM_API_KEY"], timeout=args.timeout)
    original_capacity = os.environ.get("BDBU_MODEL_SERVICE_MAX_CONCURRENCY")
    try:
        # The override is local to this benchmark process; it does not change
        # the running app or write credentials/configuration to disk.
        os.environ["BDBU_MODEL_SERVICE_MAX_CONCURRENCY"] = "1"
        serial = [_measure(client, item, timeout=args.timeout) for item in models]
        os.environ["BDBU_MODEL_SERVICE_MAX_CONCURRENCY"] = "2"
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(_measure, client, item, timeout=args.timeout) for item in models]
            parallel = [future.result() for future in futures]
        parallel_wall = time.monotonic() - started
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}))
        return 1
    finally:
        if original_capacity is None:
            os.environ.pop("BDBU_MODEL_SERVICE_MAX_CONCURRENCY", None)
        else:
            os.environ["BDBU_MODEL_SERVICE_MAX_CONCURRENCY"] = original_capacity

    serial_wall = sum(item["total_seconds"] for item in serial)
    speedup = serial_wall / parallel_wall if parallel_wall else 0.0
    serial_ttft = max(item["first_text_seconds"] or float("inf") for item in serial)
    parallel_ttft = max(item["first_text_seconds"] or float("inf") for item in parallel)
    plausible_two_slots = (
        all(item["output_characters"] > 0 for item in serial + parallel)
        and speedup >= 1.25
        and parallel_ttft <= 2 * serial_ttft
    )
    print(json.dumps({
        "status": "measured",
        "models": models,
        "serial": serial,
        "parallel": parallel,
        "serial_wall_seconds": round(serial_wall, 3),
        "parallel_wall_seconds": round(parallel_wall, 3),
        "throughput_speedup": round(speedup, 3),
        "two_slots_latency_candidate": plausible_two_slots,
        "note": "Check server GPU memory and repeat under representative document load before raising the app's slot setting.",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
