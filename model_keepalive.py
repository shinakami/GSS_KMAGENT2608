import threading
import time

from openai import OpenAI

from llm_client import create_completion


_instances: dict[str, dict] = {}
_lock = threading.Lock()


def start_keepalive(base_url: str, api_key: str, model: str, interval_seconds: int = 240) -> dict:
    key = f"{base_url}|{model}"
    with _lock:
        if key in _instances:
            return _instances[key]
        state = {"status": "warming", "last_latency": None, "last_error": "", "last_success": None}
        _instances[key] = state

    def worker():
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=150, max_retries=0)
        while True:
            started = time.perf_counter()
            try:
                response = create_completion(
                    client,
                    "低",
                    model=model,
                    messages=[{"role": "user", "content": "只回答 OK"}],
                    temperature=0.0,
                    stream=False,
                )
                _ = response.choices[0].message.content
                state.update(
                    status="ready",
                    last_latency=round(time.perf_counter() - started, 2),
                    last_error="",
                    last_success=time.time(),
                )
            except Exception as exc:
                state.update(status="error", last_error=str(exc), last_latency=None)
            time.sleep(interval_seconds)

    threading.Thread(target=worker, name="bdbu-model-keepalive", daemon=True).start()
    return state

