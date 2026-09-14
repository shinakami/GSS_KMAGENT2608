import copy
import os
import re
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from openai import BadRequestError

from .input_preflight import fit_model_context, validate_model_context
from .chat_jobs import ChatJobCancelled
from .token_budget import budget_for_model


MODEL_PRIORITY_INTERACTIVE = 10
MODEL_PRIORITY_EMBEDDING_QUERY = 20
MODEL_PRIORITY_STANDARD = 50
MODEL_PRIORITY_DOCUMENT = 90
MODEL_PRIORITY_EMBEDDING_INDEX = 95
MODEL_PRIORITY_KEEPALIVE = 100

_queue_database_init_lock = threading.Lock()
_initialized_queue_databases: set[Path] = set()


class _ModelServiceQueue:
    """One globally ordered request queue per endpoint.

    Older versions selected a local winner first and only then entered the
    cross-process queue.  A low-priority local winner could consequently hide a
    later interactive request from the global scheduler.  Every contender now
    enters the durable queue directly, so there is only one ordering decision.
    """

    def __init__(self, service_key: str = "default"):
        self.service_key = service_key

    def acquire(
        self,
        priority: int,
        cancelled: Callable[[], bool] | None,
        queue_update: Callable[[int, float], None] | None,
        *,
        capacity: int = 1,
    ) -> "_CrossProcessModelLease":
        lease = _CrossProcessModelLease(
            service_key=self.service_key,
            capacity=capacity,
        )
        lease.acquire(
            priority=priority, cancelled=cancelled, queue_update=queue_update
        )
        return lease

    @staticmethod
    def release(lease: "_CrossProcessModelLease") -> None:
        lease.release()


class _CrossProcessModelLease:
    """SQLite-backed endpoint lease shared by every Streamlit process.

    The durable ticket order covers threads and separate Streamlit processes,
    including ports 8501/8502/8503 calling the same model server. A heartbeat
    releases crashed owners after a short, bounded interval.
    """

    LEASE_SECONDS = 20.0
    STALE_TICKET_SECONDS = 30.0
    POLL_SECONDS = 0.25
    AGING_INTERVAL_SECONDS = 30.0
    # A waiting document used to need about eight minutes to catch up with a
    # newly arrived interactive request. Four minutes keeps chat responsive
    # while preventing sustained chat traffic from starving document work.
    AGING_STEP = 10

    def __init__(
        self,
        database: Path | None = None,
        *,
        service_key: str = "default",
        capacity: int = 1,
    ):
        configured = os.getenv("BDBU_MODEL_QUEUE_DB", "").strip()
        self.database = Path(database or configured or (
            Path(__file__).resolve().parents[2] / ".bdbu_data" / "model_queue.sqlite3"
        ))
        self.database.parent.mkdir(parents=True, exist_ok=True)
        self.owner = f"{os.getpid()}-{threading.get_ident()}-{uuid.uuid4().hex}"
        self.capacity = max(1, min(8, int(capacity)))
        self.service_key = ""
        self.configured_service_key = service_key
        self._stop: threading.Event | None = None
        self._heartbeat: threading.Thread | None = None
        self._lost = threading.Event()
        self._lease_deadline = 0.0
        self.release_error: str | None = None
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database, timeout=5, isolation_level=None)
        try:
            yield connection
            if connection.in_transaction:
                connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        resolved = self.database.resolve()
        with _queue_database_init_lock:
            if resolved in _initialized_queue_databases and resolved.is_file():
                try:
                    with self._connect() as connection:
                        tables = {
                            row[0] for row in connection.execute(
                                "SELECT name FROM sqlite_master WHERE type='table'"
                            )
                        }
                        columns = {
                            row[1] for row in connection.execute(
                                "PRAGMA table_info(model_queue_tickets)"
                            )
                        }
                        lease_primary_key = {
                            row[1]: int(row[5])
                            for row in connection.execute(
                                "PRAGMA table_info(model_service_leases)"
                            )
                        }
                    if {
                        "model_queue_tickets", "model_service_leases"
                    }.issubset(tables) and "created_at" in columns and (
                        lease_primary_key.get("service_key") == 1
                        and lease_primary_key.get("owner") == 2
                    ):
                        return
                except sqlite3.Error:
                    pass
                _initialized_queue_databases.discard(resolved)
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        """CREATE TABLE IF NOT EXISTS model_queue_tickets(
                            ticket_id TEXT PRIMARY KEY, service_key TEXT NOT NULL,
                            priority INTEGER NOT NULL, sequence_ns INTEGER NOT NULL,
                            touched_at REAL NOT NULL, created_at REAL
                        )"""
                    )
                    columns = {
                        row[1] for row in connection.execute("PRAGMA table_info(model_queue_tickets)")
                    }
                    if "created_at" not in columns:
                        connection.execute("ALTER TABLE model_queue_tickets ADD COLUMN created_at REAL")
                    connection.execute(
                        "UPDATE model_queue_tickets SET created_at=touched_at WHERE created_at IS NULL"
                    )
                    connection.execute(
                        """CREATE INDEX IF NOT EXISTS idx_model_queue_order
                           ON model_queue_tickets(service_key,priority,sequence_ns)"""
                    )
                    lease_info = list(
                        connection.execute("PRAGMA table_info(model_service_leases)")
                    )
                    lease_primary_key = {row[1]: int(row[5]) for row in lease_info}
                    if lease_info and not (
                        lease_primary_key.get("service_key") == 1
                        and lease_primary_key.get("owner") == 2
                    ):
                        # v1 allowed one owner per endpoint.  Preserve an active
                        # lease while migrating to the capacity-aware v2 shape.
                        connection.execute(
                            "ALTER TABLE model_service_leases RENAME TO model_service_leases_v1"
                        )
                    connection.execute(
                        """CREATE TABLE IF NOT EXISTS model_service_leases(
                            service_key TEXT NOT NULL, owner TEXT NOT NULL,
                            expires_at REAL NOT NULL,
                            PRIMARY KEY(service_key, owner)
                        )"""
                    )
                    if lease_info and not (
                        lease_primary_key.get("service_key") == 1
                        and lease_primary_key.get("owner") == 2
                    ):
                        connection.execute(
                            """INSERT OR IGNORE INTO model_service_leases
                               (service_key,owner,expires_at)
                               SELECT service_key,owner,expires_at
                               FROM model_service_leases_v1"""
                        )
                        connection.execute("DROP TABLE model_service_leases_v1")
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
            _initialized_queue_databases.add(resolved)

    def acquire(
        self,
        *,
        priority: int,
        cancelled: Callable[[], bool] | None,
        queue_update: Callable[[int, float], None] | None,
    ) -> None:
        self.service_key = self.configured_service_key
        self._lost.clear()
        self.release_error = None
        ticket_id = self.owner + "-" + uuid.uuid4().hex
        sequence_ns = time.time_ns()
        created_at = time.time()
        started = time.monotonic()
        # A momentary occupied slot is normal during hand-off.  Do not show
        # "service busy" for requests that enter the endpoint within a second.
        next_notice = started + 1.0
        with self._connect() as connection:
            connection.execute(
                """INSERT INTO model_queue_tickets
                   (ticket_id,service_key,priority,sequence_ns,touched_at,created_at)
                   VALUES(?,?,?,?,?,?)""",
                (ticket_id, self.service_key, int(priority), sequence_ns, created_at, created_at),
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
                        """DELETE FROM model_queue_tickets
                           WHERE touched_at<? AND ticket_id<>?""",
                        (now_wall - self.STALE_TICKET_SECONDS, ticket_id),
                    )
                    connection.execute(
                        "DELETE FROM model_service_leases WHERE expires_at<?", (now_wall,)
                    )
                    updated = connection.execute(
                        "UPDATE model_queue_tickets SET touched_at=? WHERE ticket_id=?",
                        (now_wall, ticket_id),
                    )
                    if updated.rowcount == 0:
                        # Another process may have considered this waiter stale
                        # during a long OS pause.  Recreate the same logical
                        # ticket instead of waiting forever for a missing row.
                        connection.execute(
                            """INSERT INTO model_queue_tickets
                               (ticket_id,service_key,priority,sequence_ns,touched_at,created_at)
                               VALUES(?,?,?,?,?,?)""",
                            (
                                ticket_id, self.service_key, int(priority),
                                sequence_ns, now_wall, created_at,
                            ),
                        )
                    ordered = connection.execute(
                        """SELECT ticket_id FROM model_queue_tickets
                           WHERE service_key=?
                           ORDER BY MAX(0, priority -
                               CAST((? - created_at) / ? AS INTEGER) * ?),
                               sequence_ns""",
                        (
                            self.service_key,
                            now_wall,
                            self.AGING_INTERVAL_SECONDS,
                            self.AGING_STEP,
                        ),
                    ).fetchall()
                    position = next(
                        (index + 1 for index, row in enumerate(ordered) if row[0] == ticket_id),
                        max(1, len(ordered)),
                    )
                    active_count = int(connection.execute(
                        "SELECT COUNT(*) FROM model_service_leases WHERE service_key=?",
                        (self.service_key,),
                    ).fetchone()[0])
                    available = max(0, self.capacity - active_count)
                    if ordered and position <= available:
                        connection.execute(
                            """INSERT INTO model_service_leases
                               (service_key,owner,expires_at) VALUES(?,?,?)""",
                            (self.service_key, self.owner, now_wall + self.LEASE_SECONDS),
                        )
                        connection.execute(
                            "DELETE FROM model_queue_tickets WHERE ticket_id=?", (ticket_id,)
                        )
                        acquired = True
                    connection.commit()
            except sqlite3.OperationalError as exc:
                message = str(exc).casefold()
                if "locked" not in message and "busy" not in message:
                    with self._connect() as cleanup:
                        cleanup.execute(
                            "DELETE FROM model_queue_tickets WHERE ticket_id=?", (ticket_id,)
                        )
                    raise
            if acquired:
                if queue_update:
                    try:
                        # Position zero is the final, exact queue duration.
                        # Periodic notices alone undercount waits below 10 s.
                        queue_update(0, time.monotonic() - started)
                    except Exception:
                        pass
                self._stop = threading.Event()
                # Publish the local deadline before the heartbeat can run.  A
                # scheduler hand-off immediately after Thread.start() could
                # otherwise observe the default 0 deadline and falsely fence
                # a freshly acquired lease on its first transient DB error.
                self._lease_deadline = time.monotonic() + self.LEASE_SECONDS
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
            time.sleep(self.POLL_SECONDS)

    def _heartbeat_loop(self) -> None:
        stop = self._stop
        if stop is None:
            return
        while not stop.wait(self.LEASE_SECONDS / 4):
            try:
                with self._connect() as connection:
                    updated = connection.execute(
                        """UPDATE model_service_leases SET expires_at=?
                           WHERE service_key=? AND owner=?""",
                        (time.time() + self.LEASE_SECONDS, self.service_key, self.owner),
                    )
                    if updated.rowcount != 1:
                        self._lost.set()
                        return
                    self._lease_deadline = time.monotonic() + self.LEASE_SECONDS
            except sqlite3.Error:
                if time.monotonic() >= self._lease_deadline:
                    self._lost.set()
                    return
                continue

    @property
    def lost(self) -> bool:
        return self._lost.is_set()

    def ensure_owned(self) -> None:
        if self.lost:
            raise RuntimeError("模型服務租約已遺失，已丟棄這次回應")
        with self._connect() as connection:
            row = connection.execute(
                """SELECT owner,expires_at FROM model_service_leases
                   WHERE service_key=? AND owner=?""",
                (self.service_key, self.owner),
            ).fetchone()
        if row is None or row[0] != self.owner or float(row[1]) < time.time():
            self._lost.set()
            raise RuntimeError("模型服務租約已遺失，已丟棄這次回應")

    def release(self) -> None:
        if not self.service_key:
            return
        stop = self._stop
        if stop is not None:
            stop.set()
        heartbeat = self._heartbeat
        if heartbeat is not None and heartbeat is not threading.current_thread():
            heartbeat.join(timeout=1.0)
        try:
            try:
                with self._connect() as connection:
                    connection.execute(
                        "DELETE FROM model_service_leases WHERE service_key=? AND owner=?",
                        (self.service_key, self.owner),
                    )
            except sqlite3.Error as exc:
                # Releasing a local scheduling record must not turn a successful
                # model response into an application failure.
                self.release_error = str(exc)
        finally:
            self.service_key = ""
            self._stop = None
            self._heartbeat = None


_service_gates: dict[str, _ModelServiceQueue] = {}
_service_gates_lock = threading.Lock()


def service_key_for_base_url(base_url: object) -> str:
    """Return the credential-free durable queue identity for one endpoint."""
    raw = str(base_url or "default").rstrip("/")
    try:
        parsed = urlsplit(raw)
        if parsed.hostname:
            host = parsed.hostname
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = host + (f":{parsed.port}" if parsed.port is not None else "")
            # Queue identity needs endpoint location, never URL credentials,
            # query tokens, or fragments that would then be stored in SQLite.
            raw = urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except ValueError:
        pass
    return raw.casefold()


def _service_key(client) -> str:
    return service_key_for_base_url(getattr(client, "base_url", "default"))


def _service_gate_for_key(key: str) -> _ModelServiceQueue:
    with _service_gates_lock:
        return _service_gates.setdefault(key, _ModelServiceQueue(key))


def _service_gate(client) -> _ModelServiceQueue:
    return _service_gate_for_key(_service_key(client))


def _bounded_concurrency(name: str, default: int = 1) -> int:
    try:
        return max(1, min(8, int(os.getenv(name, str(default)))))
    except (TypeError, ValueError):
        return default


def _workload_service_gate(
    base_url: object,
    *,
    workload: str,
    slots: int,
) -> _ModelServiceQueue:
    """Return the one global scheduler for a physical model endpoint.

    ``workload`` and ``slots`` remain in the signature for caller compatibility,
    but they must never split a physical endpoint into unrelated queues.  The
    capacity is enforced atomically by the durable lease table instead.
    """
    base = service_key_for_base_url(base_url)
    return _service_gate_for_key(base)


def _endpoint_capacity(requested: int | None = None) -> int:
    configured = os.getenv("BDBU_MODEL_SERVICE_MAX_CONCURRENCY", "").strip()
    if configured:
        try:
            return max(1, min(8, int(configured)))
        except ValueError:
            return 1
    try:
        return max(1, min(8, int(requested or 1)))
    except (TypeError, ValueError):
        return 1


@contextmanager
def model_service_capacity(
    base_url: object,
    *,
    priority: int,
    cancelled: Callable[[], bool] | None = None,
    queue_update: Callable[[int, float], None] | None = None,
    workload: str = "embedding",
    max_concurrency: int | None = None,
):
    """Share the durable endpoint capacity with non-chat model workloads.

    Embedding uses this only when its endpoint is the same as the configured
    chat endpoint.  Callers must acquire this lease before any private/local
    semaphore so every path has one lock order and cannot form an ABBA cycle.
    """
    requested_slots = max_concurrency or _bounded_concurrency(
        "BDBU_EMBEDDING_SERVICE_MAX_CONCURRENCY", 1
    )
    slots = _endpoint_capacity(requested_slots)
    gate = _workload_service_gate(base_url, workload=workload, slots=slots)
    lease = gate.acquire(
        priority,
        cancelled,
        queue_update,
        capacity=slots,
    )
    try:
        yield lease
    finally:
        gate.release(lease)


class _GatedStream:
    """Hold the model-service slot until the response stream is closed."""

    def __init__(self, stream, gate: _ModelServiceQueue, lease: _CrossProcessModelLease):
        self._stream = stream
        self._iterator = iter(stream)
        self._gate = gate
        self._lease = lease
        self._released = False

    def _release(self) -> None:
        if not self._released:
            self._released = True
            self._gate.release(self._lease)

    def __iter__(self):
        return self

    def __next__(self):
        if self._lease.lost:
            self._release()
            raise RuntimeError("模型服務租約已遺失，已停止接收這次串流")
        try:
            value = next(self._iterator)
            if self._lease.lost:
                self._release()
                raise RuntimeError("模型服務租約已遺失，已丟棄這次串流")
            return value
        except StopIteration:
            # The heartbeat is asynchronous.  Fence synchronously at EOF so a
            # row stolen just before the final chunks can never be accepted as
            # a successfully completed response.
            try:
                self._lease.ensure_owned()
            finally:
                self._release()
            raise
        except BaseException:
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
    "完整": (
        "除非使用者明確要求簡短，請提供完整且結構清楚的回答。先給結論，再涵蓋關鍵依據、"
        "可公開檢驗的分析與推論、限制與不確定性，以及適用時的後續步驟；不得只重列資料後提早結束。"
    ),
}

REASONING_INSTRUCTIONS = {
    "低": "使用直接、低延遲的推理方式，處理明確問題時不要過度分析。",
    "中": "進行適度驗證與推理，檢查關鍵假設後再回答。",
    "高": "進行深入推理與交叉檢查，處理複雜問題時先充分規劃並驗證一致性，但不要輸出隱藏思考過程。",
}

REASONING_VALUES = {"低": "low", "中": "medium", "高": "high"}
_reasoning_capabilities: dict[tuple[str, str], bool] = {}
_reasoning_capabilities_lock = threading.Lock()
_CONTEXT_CONTRACT_KEYS = (
    "response_format", "tools", "tool_choice", "functions", "function_call",
)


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


def _reasoning_effort_unsupported(exc: Exception) -> bool:
    """Accept only an error that explicitly identifies reasoning_effort.

    A generic ``unsupported parameter`` error may refer to response_format,
    tools, or another contract.  Retrying such a request without reasoning used
    to duplicate the same failing model call before the real compatibility
    handler could run.
    """
    message = str(exc).casefold()
    return "reasoning_effort" in message and any(token in message for token in (
        "unsupported", "not support", "unknown parameter", "unexpected keyword",
        "unrecognized", "not implemented", "unimplemented", "extra_forbidden",
        "unexpected reasoning_effort",
    ))


def _wait_retry(delay: float, cancelled: Callable[[], bool] | None) -> None:
    deadline = time.monotonic() + delay
    while time.monotonic() < deadline:
        if cancelled and cancelled():
            raise ChatJobCancelled()
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def structured_output_unsupported(exc: Exception) -> bool:
    """Recognize endpoint capability errors for JSON-Schema constrained output.

    LiteLLM-backed local gateways may reject an otherwise valid Draft 2020-12
    schema as a grammar capability error without mentioning
    ``response_format`` in the message (for example, ``uniqueItems`` is not
    implemented).  Only those explicit capability failures may fall back to
    prompt-constrained JSON; malformed requests must still fail loudly.
    """

    message = str(exc).casefold()
    explicit_parameter = any(
        token in message for token in ("response_format", "json_schema", "json schema")
    ) and any(token in message for token in (
        "unsupported", "not support", "unknown parameter", "unexpected keyword",
        "unrecognized", "not implemented", "unimplemented",
    ))
    grammar_capability = (
        "grammar error" in message
        and any(token in message for token in (
            "unimplemented keys", "unsupported keys", "not implemented", "not supported",
        ))
    )
    return bool(explicit_parameter or grammar_capability)


def compatible_response_format(response_format: dict, exc: Exception) -> tuple[dict | None, list[str]]:
    """Remove only gateway-reported unsupported schema keywords.

    The returned schema is a transport grammar, not the acceptance contract;
    callers must still validate the response against the original full schema.
    """

    message = str(exc)
    match = re.search(r"unimplemented keys?\s*:\s*\[([^\]]*)\]", message, re.IGNORECASE)
    if not match:
        return None, []
    unsupported = sorted(set(re.findall(r'["\']([^"\']+)["\']', match.group(1))))
    if not unsupported:
        return None, []
    result = copy.deepcopy(response_format)
    schema = ((result.get("json_schema") or {}).get("schema"))
    if not isinstance(schema, dict):
        return None, []
    removed: set[str] = set()

    def strip(value, *, property_names: bool = False):
        if isinstance(value, list):
            return [strip(item) for item in value]
        if not isinstance(value, dict):
            return value
        output = {}
        for key, item in value.items():
            if not property_names and key in unsupported:
                removed.add(key)
                continue
            if key in {"properties", "$defs", "definitions", "patternProperties"} and isinstance(item, dict):
                output[key] = {
                    child_key: strip(child_value)
                    for child_key, child_value in item.items()
                }
            else:
                output[key] = strip(item)
        return output

    result["json_schema"]["schema"] = strip(schema)
    return (result, sorted(removed)) if removed else (None, [])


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
    source_messages = kwargs.pop("messages", None) or []
    context_contract = {
        key: kwargs[key] for key in _CONTEXT_CONTRACT_KEYS if key in kwargs
    }
    contract_tokens = (
        validate_model_context(context_contract, max_tokens=2_000_000_000)
        if context_contract else 0
    )
    queue_workload = str(kwargs.pop("queue_workload", "llm") or "llm")
    queue_slots = kwargs.pop("queue_slots", None)
    if queue_slots is None:
        queue_slots = _bounded_concurrency("BDBU_LLM_MAX_CONCURRENCY", 1)
    gate = _workload_service_gate(
        getattr(client, "base_url", "default"),
        workload=queue_workload,
        slots=int(queue_slots),
    )
    endpoint_key = _service_key(client)
    explicit_fallbacks = kwargs.pop("fallback_models", None)
    # Model availability configuration is not a routing policy. Every
    # production caller that permits failover must pass a task-ranked list;
    # omission is intentionally fail-closed on the requested model.
    fallback_models = list(explicit_fallbacks or [])
    models = list(dict.fromkeys([requested_model, *(fallback_models or [])]))
    models = [item for item in models if item]
    if not models:
        raise ValueError("沒有可用的模型名稱")
    stream_requested = bool(kwargs.get("stream"))
    last_error: Exception | None = None
    for model_index, active_model in enumerate(models):
        # A routed fallback may have a smaller context window than the requested
        # model. Re-budget from the immutable source messages for every model;
        # never reuse a payload fitted only for the primary model.
        try:
            token_budget = budget_for_model(
                active_model,
                base_url=getattr(client, "base_url", "default"),
                requested_output_tokens=requested_output,
                structured=structured_output,
                document=priority >= MODEL_PRIORITY_DOCUMENT,
            )
            message_input_budget = token_budget.max_input_tokens - contract_tokens
            if message_input_budget < 1_024:
                raise ValueError(
                    f"模型 {active_model} 的 tools/response schema 預估占用 "
                    f"{contract_tokens:,} tokens，超過此模型的可用輸入預算"
                )
            prepared_messages, context_audit = fit_model_context(
                source_messages, max_tokens=message_input_budget
            )
            total_input_tokens = validate_model_context(
                {"messages": prepared_messages, **context_contract},
                max_tokens=token_budget.max_input_tokens,
            )
        except ValueError as exc:
            last_error = exc
            if model_index + 1 < len(models):
                continue
            raise
        context_audit["budget"] = token_budget.to_dict()
        context_audit["active_model"] = active_model
        context_audit["request_contract_estimated_tokens"] = contract_tokens
        context_audit["message_input_budget"] = message_input_budget
        context_audit["original_estimated_tokens"] += contract_tokens
        context_audit["final_estimated_tokens"] = total_input_tokens
        if context_update:
            try:
                context_update(context_audit)
            except Exception:
                pass
        request_kwargs = {**kwargs, "messages": prepared_messages}
        capability_key = (endpoint_key, active_model)
        for attempt in range(1, 4):
            lease = gate.acquire(
                priority,
                cancelled,
                queue_update,
                capacity=_endpoint_capacity(int(queue_slots)),
            )
            if cancelled and cancelled():
                gate.release(lease)
                raise ChatJobCancelled()
            try:
                try:
                    with _reasoning_capabilities_lock:
                        reasoning_supported = _reasoning_capabilities.get(capability_key)
                    if reasoning_supported is False:
                        result = client.chat.completions.create(model=active_model, **request_kwargs)
                    else:
                        result = client.chat.completions.create(
                            model=active_model,
                            reasoning_effort=REASONING_VALUES[reasoning],
                            **request_kwargs,
                        )
                        with _reasoning_capabilities_lock:
                            _reasoning_capabilities[capability_key] = True
                        from .model_capabilities import record_capability
                        record_capability(
                            getattr(client, "base_url", "default"), active_model,
                            "reasoning_effort", True, source="runtime_success",
                        )
                except (BadRequestError, TypeError) as exc:
                    if not _reasoning_effort_unsupported(exc):
                        raise
                    with _reasoning_capabilities_lock:
                        _reasoning_capabilities[capability_key] = False
                    from .model_capabilities import record_capability
                    record_capability(
                        getattr(client, "base_url", "default"), active_model,
                        "reasoning_effort", False, source="runtime_rejection",
                    )
                    result = client.chat.completions.create(model=active_model, **request_kwargs)
                if structured_output:
                    from .model_capabilities import record_capability
                    record_capability(
                        getattr(client, "base_url", "default"), active_model,
                        "structured_outputs", True, source="runtime_acceptance",
                    )
                if stream_requested:
                    return _GatedStream(result, gate, lease)
                if cancelled and cancelled():
                    raise ChatJobCancelled()
                lease.ensure_owned()
                gate.release(lease)
                return result
            except Exception as exc:
                gate.release(lease)
                last_error = exc
                from .model_capabilities import learn_context_window, record_capability
                learn_context_window(
                    getattr(client, "base_url", "default"), active_model, exc
                )
                if structured_output and structured_output_unsupported(exc):
                    record_capability(
                        getattr(client, "base_url", "default"), active_model,
                        "structured_outputs", False, source="runtime_rejection",
                    )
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
