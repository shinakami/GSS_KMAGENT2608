import threading
from typing import Callable

from openai import BadRequestError


_service_gates: dict[str, threading.BoundedSemaphore] = {}
_service_gates_lock = threading.Lock()


def _service_key(client) -> str:
    return str(getattr(client, "base_url", "default")).rstrip("/").casefold()


def _service_gate(client) -> threading.BoundedSemaphore:
    key = _service_key(client)
    with _service_gates_lock:
        return _service_gates.setdefault(key, threading.BoundedSemaphore(1))


def _acquire_model_slot(gate: threading.BoundedSemaphore, cancelled: Callable[[], bool] | None) -> None:
    while True:
        if cancelled and cancelled():
            raise InterruptedError("model request cancelled while queued")
        if gate.acquire(timeout=0.1):
            if cancelled and cancelled():
                gate.release()
                raise InterruptedError("model request cancelled while queued")
            return


class _GatedStream:
    """Hold the model-service slot until the response stream is closed."""

    def __init__(self, stream, gate: threading.BoundedSemaphore):
        self._stream = stream
        self._iterator = iter(stream)
        self._gate = gate
        self._released = False

    def _release(self) -> None:
        if not self._released:
            self._released = True
            self._gate.release()

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            self._release()
            raise
        except Exception:
            self._release()
            raise

    def close(self):
        try:
            close = getattr(self._stream, "close", None)
            if close:
                return close()
        finally:
            self._release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


SPEED_INSTRUCTIONS = {
    "快速": "優先快速作答。先給直接結論，只保留必要說明，避免重複與冗長鋪陳。",
    "平衡": "在速度與完整度間取得平衡。先回答核心問題，再補充必要依據與注意事項。",
    "完整": "提供完整且結構清楚的回答。涵蓋重要細節、限制、依據與可執行步驟。",
}

REASONING_INSTRUCTIONS = {
    "低": "使用直接、低延遲的推理方式，處理明確問題時不要過度分析。",
    "中": "進行適度驗證與推理，檢查關鍵假設後再回答。",
    "高": "進行深入推理與交叉檢查，處理複雜問題時先充分規劃並驗證一致性，但不要輸出隱藏思考過程。",
}

REASONING_VALUES = {"低": "low", "中": "medium", "高": "high"}


def behavior_instruction(speed: str, reasoning: str) -> str:
    return SPEED_INSTRUCTIONS[speed] + "\n" + REASONING_INSTRUCTIONS[reasoning]


def create_completion(
    client,
    reasoning: str,
    *,
    cancelled: Callable[[], bool] | None = None,
    **kwargs,
):
    """Serialize only active model calls for one service, not whole workflows."""
    gate = _service_gate(client)
    _acquire_model_slot(gate, cancelled)
    stream_requested = bool(kwargs.get("stream"))
    try:
        try:
            result = client.chat.completions.create(
                reasoning_effort=REASONING_VALUES[reasoning],
                **kwargs,
            )
        except (BadRequestError, TypeError) as exc:
            message = str(exc).lower()
            unsupported = any(term in message for term in ("reasoning_effort", "unknown", "unsupported", "unexpected"))
            if not unsupported:
                raise
            result = client.chat.completions.create(**kwargs)
        if stream_requested:
            return _GatedStream(result, gate)
        gate.release()
        return result
    except Exception:
        gate.release()
        raise
