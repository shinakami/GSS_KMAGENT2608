import heapq
import itertools
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

from openai import BadRequestError

from .input_preflight import fit_model_context, validate_model_context
from .chat_jobs import ChatJobCancelled
from .token_budget import budget_for_model


MODEL_PRIORITY_INTERACTIVE = 10
MODEL_PRIORITY_STANDARD = 50
MODEL_PRIORITY_DOCUMENT = 90
MODEL_PRIORITY_KEEPALIVE = 100


class _ModelServiceQueue:
    """One active request per endpoint, selected from a cancellable priority queue."""

    def __init__(self, service_key: str = "default"):
        self._condition = threading.Condition()
        self._waiting: list[tuple[int, int, dict]] = []
        self._sequence = itertools.count()
        self._active = False
        self._cross_process = _CrossProcessModelLease(service_key=service_key)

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
                    break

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
        try:
            self._cross_process.acquire(
                priority=priority, cancelled=cancelled, queue_update=queue_update
            )
        except Exception:
            with self._condition:
                self._active = False
                self._condition.notify_all()
            raise

    def _discard_cancelled(self) -> None:
        while self._waiting and self._waiting[0][2]["cancelled"]:
            heapq.heappop(self._waiting)

    def release(self) -> None:
        self._cross_process.release()
        with self._condition:
            if not self._active:
                return
            self._active = False
            self._condition.notify_all()


class _CrossProcessModelLease:
    """SQLite-backed endpoint lease shared by every Streamlit process.

    The in-memory queue keeps threads in one process ordered; this lease closes
    the old gap where ports 8501/8502/8503 could all call the same model server.
    A heartbeat releases crashed owners after a short, bounded interval.
    """

    LEASE_SECONDS = 20.0
    STALE_TICKET_SECONDS = 30.0

    def __init__(self, database: Path | None = None, *, service_key: str = "default"):
        configured = os.getenv("BDBU_MODEL_QUEUE_DB", "").strip()
        self.database = Path(database or configured or (
            Path(__file__).resolve().parents[2] / ".bdbu_data" / "model_queue.sqlite3"
        ))
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.owner = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}"
        self.service_key = ""
        self.configured_service_key = service_key
        self._stop = threading.Event()
        self._heartbeat: threading.Thread | None = None
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database, timeout=5, isolation_level=None)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """CREATE TABLE IF NOT EXISTS model_queue_tickets(
                    ticket_id TEXT PRIMARY KEY, service_key TEXT NOT NULL,
                    priority INTEGER NOT NULL, sequence_ns INTEGER NOT NULL,
                    touched_at REAL NOT NULL
                )"""
            )
            connection.execute(
                """CREATE INDEX IF NOT EXISTS idx_model_queue_order
                   ON model_queue_tickets(service_key,priority,sequence_ns)"""
            )
            connection.execute(
                """CREATE TABLE IF NOT EXISTS model_service_leases(
                    service_key TEXT PRIMARY KEY, owner TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )"""
            )

    def acquire(
        self,
        *,
        priority: int,
        cancelled: Callable[[], bool] | None,
        queue_update: Callable[[int, float], None] | None,
    ) -> None:
        self.service_key = self.configured_service_key
        ticket_id = self.owner + "-" + uuid.uuid4().hex
        sequence_ns = time.time_ns()
        started = time.monotonic()
        next_notice = started
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO model_queue_tickets VALUES(?,?,?,?,?)",
                (ticket_id, self.service_key, int(priority), sequence_ns, time.time()),
            )
        while True:
            if cancelled and cancelled():
                with self._connect() as connection:
                    connection.execute("DELETE FROM model_queue_tickets WHERE ticket_id=?", (ticket_id,))
                raise ChatJobCancelled()
            now_wall = time.time()
            acquired = False
            position = 1
            try:
                with self._connect() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    connection.execute(
                        "DELETE FROM model_queue_tickets WHERE touched_at<?",
                        (now_wall - self.STALE_TICKET_SECONDS,),
                    )
                    connection.execute(
                        "DELETE FROM model_service_leases WHERE expires_at<?", (now_wall,)
                    )
                    connection.execute(
                        "UPDATE model_queue_tickets SET touched_at=? WHERE ticket_id=?",
                        (now_wall, ticket_id),
                    )
                    ordered = connection.execute(
                        """SELECT ticket_id FROM model_queue_tickets
                           WHERE service_key=? ORDER BY priority,sequence_ns""",
                        (self.service_key,),
                    ).fetchall()
                    position = next(
                        (index + 1 for index, row in enumerate(ordered) if row[0] == ticket_id),
                        max(1, len(ordered)),
                    )
                    active = connection.execute(
                        "SELECT owner FROM model_service_leases WHERE service_key=?",
                        (self.service_key,),
                    ).fetchone()
                    if ordered and ordered[0][0] == ticket_id and active is None:
                        connection.execute(
                            "INSERT INTO model_service_leases VALUES(?,?,?)",
                            (self.service_key, self.owner, now_wall + self.LEASE_SECONDS),
                        )
                        connection.execute(
                            "DELETE FROM model_queue_tickets WHERE ticket_id=?", (ticket_id,)
                        )
                        acquired = True
                    connection.commit()
            except sqlite3.OperationalError:
                pass
            if acquired:
                self._stop.clear()
                self._heartbeat = threading.Thread(
                    target=self._heartbeat_loop,
                    name="bdbu-model-lease-heartbeat",
                    daemon=True,
                )
                self._heartbeat.start()
                return
            now = time.monotonic()
            if queue_update and now >= next_notice:
                try:
                    queue_update(position, now - started)
                except Exception:
                    pass
                next_notice = now + 10.0
            time.sleep(0.1)

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.LEASE_SECONDS / 4):
            try:
                with self._connect() as connection:
                    connection.execute(
                        """UPDATE model_service_leases SET expires_at=?
                           WHERE service_key=? AND owner=?""",
                        (time.time() + self.LEASE_SECONDS, self.service_key, self.owner),
                    )
            except sqlite3.Error:
                continue

    def release(self) -> None:
        if not self.service_key:
            return
        self._stop.set()
        try:
            with self._connect() as connection:
                connection.execute(
                    "DELETE FROM model_service_leases WHERE service_key=? AND owner=?",
                    (self.service_key, self.owner),
                )
        finally:
            self.service_key = ""


_service_gates: dict[str, _ModelServiceQueue] = {}
_service_gates_lock = threading.Lock()


def _service_key(client) -> str:
    return str(getattr(client, "base_url", "default")).rstrip("/").casefold()


def _service_gate(client) -> _ModelServiceQueue:
    key = _service_key(client)
    with _service_gates_lock:
        return _service_gates.setdefault(key, _ModelServiceQueue(key))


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


def _is_transient_model_error(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.casefold()
    message = str(exc).casefold()
    return bool(
        status == 429
        or (isinstance(status, int) and status >= 500)
        or any(token in name for token in ("connection", "timeout", "ratelimit", "internalserver"))
        or any(token in message for token in (
            "connection error", "timed out", "timeout", "temporarily unavailable",
            "service unavailable", "bad gateway", "gateway timeout", "cold start",
        ))
    )


def _model_unavailable_error(exc: Exception) -> bool:
    message = str(exc).casefold()
    return any(token in message for token in (
        "model not found", "unknown model", "model unavailable", "model group fallbacks=none",
    )) and "context size" not in message and "tokens" not in message


def _wait_retry(delay: float, cancelled: Callable[[], bool] | None) -> None:
    deadline = time.monotonic() + delay
    while time.monotonic() < deadline:
        if cancelled and cancelled():
            raise ChatJobCancelled()
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def create_completion(
    client,
    reasoning: str,
    *,
    cancelled: Callable[[], bool] | None = None,
    priority: int = MODEL_PRIORITY_STANDARD,
    queue_update: Callable[[int, float], None] | None = None,
    **kwargs,
):
    """Run a resilient endpoint request through the shared service queue."""
    context_update = kwargs.pop("context_update", None)
    requested_model = str(kwargs.pop("model", ""))
    structured_output = bool(kwargs.pop("structured_output", False) or kwargs.get("response_format"))
    requested_output = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens")
    token_budget = budget_for_model(
        requested_model,
        requested_output_tokens=requested_output,
        structured=structured_output,
        document=priority >= MODEL_PRIORITY_DOCUMENT,
    )
    prepared_messages, context_audit = fit_model_context(
        kwargs.get("messages") or [], max_tokens=token_budget.max_input_tokens
    )
    kwargs["messages"] = prepared_messages
    validate_model_context(prepared_messages, max_tokens=token_budget.max_input_tokens)
    context_audit["budget"] = token_budget.to_dict()
    if context_update:
        try:
            context_update(context_audit)
        except Exception:
            pass
    gate = _service_gate(client)
    explicit_fallbacks = kwargs.pop("fallback_models", None)
    configured_fallbacks = [
        item.strip() for item in os.getenv(
            "LOCAL_LLM_MODELS", "gemma-4-31b,gemma-4-26b-a4b,gpt-oss-20b"
        ).split(",") if item.strip()
    ]
    fallback_models = explicit_fallbacks if explicit_fallbacks is not None else configured_fallbacks
    models = list(dict.fromkeys([requested_model, *(fallback_models or [])]))
    models = [item for item in models if item]
    if not models:
        raise ValueError("沒有可用的模型名稱")
    stream_requested = bool(kwargs.get("stream"))
    last_error: Exception | None = None
    for model_index, active_model in enumerate(models):
        for attempt in range(1, 4):
            gate.acquire(priority, cancelled, queue_update)
            try:
                try:
                    result = client.chat.completions.create(
                        model=active_model,
                        reasoning_effort=REASONING_VALUES[reasoning],
                        **kwargs,
                    )
                except (BadRequestError, TypeError) as exc:
                    message = str(exc).lower()
                    unsupported = any(
                        term in message for term in
                        ("reasoning_effort", "unsupported parameter", "unexpected keyword")
                    )
                    if not unsupported:
                        raise
                    result = client.chat.completions.create(model=active_model, **kwargs)
                if stream_requested:
                    return _GatedStream(result, gate)
                gate.release()
                return result
            except Exception as exc:
                gate.release()
                last_error = exc
                transient = _is_transient_model_error(exc)
                unavailable = _model_unavailable_error(exc)
                if transient and attempt < 3:
                    _wait_retry(float(attempt), cancelled)
                    continue
                if unavailable or (transient and model_index + 1 < len(models)):
                    break
                raise
    assert last_error is not None
    raise last_error
