"""Keep only the currently selected model warm with one shared worker."""

import threading
import time

from openai import OpenAI

from .llm_client import MODEL_PRIORITY_KEEPALIVE, create_completion


_instances: dict[str, dict] = {}
_lock = threading.Lock()
_wake = threading.Event()
_active: dict | None = None
_worker_started = False


def start_keepalive(base_url: str, api_key: str, model: str, interval_seconds: int = 600) -> dict:
    global _active, _worker_started
    key = f"{base_url}|{model}"
    with _lock:
        state = _instances.setdefault(
            key,
            {"status": "warming", "last_latency": None, "last_error": "", "last_success": None},
        )
        changed = not _active or _active.get("key") != key
        _active = {
            "key": key,
            "base_url": base_url,
            "api_key": api_key,
            "model": model,
            "interval_seconds": max(120, int(interval_seconds)),
        }
        should_start = not _worker_started
        if should_start:
            _worker_started = True

    def worker() -> None:
        while True:
            with _lock:
                config = dict(_active or {})
                current_state = _instances.get(config.get("key"))
            if not config or current_state is None:
                _wake.wait(60)
                _wake.clear()
                continue
            client = OpenAI(
                base_url=config["base_url"], api_key=config["api_key"], timeout=120, max_retries=0
            )
            started = time.perf_counter()
            try:
                response = create_completion(
                    client,
                    "低",
                    priority=MODEL_PRIORITY_KEEPALIVE,
                    model=config["model"],
                    messages=[{"role": "user", "content": "只回答 OK"}],
                    temperature=0.0,
                    stream=False,
                )
                _ = response.choices[0].message.content
                current_state.update(
                    status="ready",
                    last_latency=round(time.perf_counter() - started, 2),
                    last_error="",
                    last_success=time.time(),
                )
            except Exception as exc:
                current_state.update(status="error", last_error=str(exc), last_latency=None)
            _wake.wait(config["interval_seconds"])
            _wake.clear()

    if should_start:
        threading.Thread(target=worker, name="bdbu-model-keepalive", daemon=True).start()
    elif changed:
        state.update(status="warming", last_error="")
        _wake.set()
    return state
