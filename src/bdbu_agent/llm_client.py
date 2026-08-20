import heapq
import itertools
import threading
import time
from typing import Callable

from openai import BadRequestError

from .input_preflight import validate_model_context


MODEL_PRIORITY_INTERACTIVE = 10
MODEL_PRIORITY_STANDARD = 50
MODEL_PRIORITY_DOCUMENT = 90
MODEL_PRIORITY_KEEPALIVE = 100


class _ModelServiceQueue:
    """One active request per endpoint, selected from a cancellable priority queue."""

    def __init__(self):
        self._condition = threading.Condition()
        self._waiting: list[tuple[int, int, dict]] = []
        self._sequence = itertools.count()
        self._active = False

    def acquire(
        self,
        priority: int,
        cancelled: Callable[[], bool] | None,
        queue_update: Callable[[int, float], None] | None,
    ) -> None:
        ticket = {"cancelled": False}
        entry = (int(priority), next(self._sequence), ticket)
        started = time.monotonic()
        next_notice = started
        with self._condition:
            heapq.heappush(self._waiting, entry)
            self._condition.notify_all()

        while True:
            notice = None
            with self._condition:
                if cancelled and cancelled():
                    ticket["cancelled"] = True
                    self._discard_cancelled()
                    self._condition.notify_all()
                    raise InterruptedError("model request cancelled while queued")

                self._discard_cancelled()
                if not self._active and self._waiting and self._waiting[0] is entry:
                    heapq.heappop(self._waiting)
                    self._active = True
                    return

                now = time.monotonic()
                if queue_update and now >= next_notice:
                    ordered = sorted(item for item in self._waiting if not item[2]["cancelled"])
                    position = next(
                        (index + 1 for index, item in enumerate(ordered) if item is entry),
                        len(ordered),
                    )
                    notice = (position, now - started)
                    next_notice = now + 10.0
                self._condition.wait(timeout=0.1)

            if notice:
                try:
                    queue_update(*notice)
                except Exception:
                    pass

    def _discard_cancelled(self) -> None:
        while self._waiting and self._waiting[0][2]["cancelled"]:
            heapq.heappop(self._waiting)

    def release(self) -> None:
        with self._condition:
            if not self._active:
                return
            self._active = False
            self._condition.notify_all()


_service_gates: dict[str, _ModelServiceQueue] = {}
_service_gates_lock = threading.Lock()


def _service_key(client) -> str:
    return str(getattr(client, "base_url", "default")).rstrip("/").casefold()


def _service_gate(client) -> _ModelServiceQueue:
    key = _service_key(client)
    with _service_gates_lock:
        return _service_gates.setdefault(key, _ModelServiceQueue())


class _GatedStream:
    """Hold the model-service slot until the response stream is closed."""

    def __init__(self, stream, gate: _ModelServiceQueue):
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
    priority: int = MODEL_PRIORITY_STANDARD,
    queue_update: Callable[[int, float], None] | None = None,
    **kwargs,
):
    """Run one endpoint request at a time while allowing interactive work to jump ahead."""
    validate_model_context(kwargs.get("messages") or [])
    gate = _service_gate(client)
    gate.acquire(priority, cancelled, queue_update)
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
