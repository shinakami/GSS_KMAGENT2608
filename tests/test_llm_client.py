import sqlite3
import threading
import time

import pytest

from src.bdbu_agent.input_preflight import validate_model_context
from src.bdbu_agent.llm_client import (
    MODEL_PRIORITY_DOCUMENT,
    MODEL_PRIORITY_INTERACTIVE,
    MODEL_PRIORITY_STANDARD,
    _CrossProcessModelLease,
    _GatedStream,
    _ModelServiceQueue,
    _service_key,
    behavior_instruction,
    compatible_response_format,
    create_completion,
    structured_output_unsupported,
)


class _Completions:
    def __init__(self, reject_reasoning=False):
        self.reject_reasoning = reject_reasoning
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_reasoning and "reasoning_effort" in kwargs:
            raise TypeError("unexpected reasoning_effort")
        return kwargs


class _Client:
    def __init__(self, reject_reasoning=False):
        completions = _Completions(reject_reasoning)
        self.chat = type("Chat", (), {"completions": completions})()


def test_structured_output_capability_error_recognizes_litellm_grammar_rejection():
    error = RuntimeError('Grammar error: Unimplemented keys: ["uniqueItems"]')
    assert structured_output_unsupported(error) is True
    assert structured_output_unsupported(RuntimeError("invalid JSON body")) is False


def test_compatible_response_format_removes_only_reported_schema_keywords():
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "contract",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    # A property is user data, not a JSON-Schema keyword.
                    "uniqueItems": {"type": "string"},
                    "values": {
                        "type": "array",
                        "items": {"type": "string"},
                        "uniqueItems": True,
                    },
                },
            },
        },
    }

    compatible, removed = compatible_response_format(
        response_format,
        RuntimeError('Grammar error: Unimplemented keys: ["uniqueItems"]'),
    )

    assert removed == ["uniqueItems"]
    assert compatible is not None
    schema = compatible["json_schema"]["schema"]
    assert "uniqueItems" in schema["properties"]
    assert "uniqueItems" not in schema["properties"]["values"]
    # The full local acceptance contract must remain immutable.
    assert response_format["json_schema"]["schema"]["properties"]["values"]["uniqueItems"] is True


def test_native_reasoning_parameter():
    client = _Client()
    result = create_completion(client, "高", model="test", messages=[])
    assert result["reasoning_effort"] == "high"


def test_reasoning_compatibility_retry():
    client = _Client(reject_reasoning=True)
    result = create_completion(client, "中", model="test", messages=[])
    assert "reasoning_effort" not in result
    assert len(client.chat.completions.calls) == 2


def test_behavior_instructions_exist():
    assert "快速" in behavior_instruction("快速", "低")
    assert "深入" in behavior_instruction("完整", "高")


def test_service_queue_key_does_not_persist_url_credentials_or_query_tokens():
    client = type("Client", (), {
        "base_url": "https://queue-user:queue-password@example.test/v1?api_key=secret"
    })()
    key = _service_key(client)
    assert key == "https://example.test/v1"
    assert "queue-user" not in key
    assert "secret" not in key


def test_stream_fences_lease_synchronously_before_accepting_eof():
    class Lease:
        lost = False

        def ensure_owned(self):
            raise RuntimeError("fenced at eof")

    class Gate:
        released = False

        def release(self, _lease):
            self.released = True

    gate = Gate()
    stream = _GatedStream(iter(["partial"]), gate, Lease())
    assert next(stream) == "partial"
    try:
        next(stream)
    except RuntimeError as exc:
        assert "fenced at eof" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("lease fence was not checked at EOF")
    assert gate.released is True


def test_transient_connection_error_retries_before_succeeding(monkeypatch):
    monkeypatch.setattr("src.bdbu_agent.llm_client._wait_retry", lambda *_args: None)

    class FlakyCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise ConnectionError("Connection error")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://retry-test/v1",
        "chat": type("Chat", (), {"completions": FlakyCompletions()})(),
    })()
    result = create_completion(
        client, "中", model="primary", fallback_models=[], messages=[]
    )
    assert result["model"] == "primary"
    assert client.chat.completions.calls == 3


def test_unavailable_model_uses_configured_fallback():
    calls = []

    class FallbackCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            if kwargs["model"] == "primary":
                raise ValueError("model not found")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://fallback-test/v1",
        "chat": type("Chat", (), {"completions": FallbackCompletions()})(),
    })()
    result = create_completion(
        client, "中", model="primary", fallback_models=["secondary"], messages=[]
    )
    assert result["model"] == "secondary"
    assert calls == ["primary", "secondary"]


def test_explicit_empty_fallback_list_ignores_environment_models(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_MODELS", "environment-a,environment-b")
    calls = []

    class UnavailableCompletions:
        def create(self, **kwargs):
            calls.append(kwargs["model"])
            raise ValueError("model not found")

    client = type("Client", (), {
        "base_url": "http://explicit-no-fallback/v1",
        "chat": type("Chat", (), {"completions": UnavailableCompletions()})(),
    })()

    with pytest.raises(ValueError, match="model not found"):
        create_completion(
            client,
            "中",
            model="primary-only",
            fallback_models=[],
            messages=[],
        )
    assert calls == ["primary-only"]


def test_fallback_model_gets_its_own_smaller_context_budget(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_PRIMARY_LARGE", "65536")
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_FALLBACK_SMALL", "8192")
    calls = []
    audits = []

    class FallbackCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if kwargs["model"] == "primary-large":
                raise ValueError("model not found")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://fallback-context-test/v1",
        "chat": type("Chat", (), {"completions": FallbackCompletions()})(),
    })()
    messages = []
    for turn in range(10):
        messages.extend((
            {"role": "user", "content": f"{turn}:" + "長" * 1_500},
            {"role": "assistant", "content": "回" * 200},
        ))

    result = create_completion(
        client,
        "中",
        model="primary-large",
        fallback_models=["fallback-small"],
        messages=messages,
        context_update=audits.append,
    )

    assert result["model"] == "fallback-small"
    primary_call, fallback_call = calls
    assert len(primary_call["messages"]) == len(messages)
    assert len(fallback_call["messages"]) < len(primary_call["messages"])
    fallback_audit = next(item for item in audits if item["active_model"] == "fallback-small")
    assert validate_model_context(
        fallback_call["messages"],
        max_tokens=fallback_audit["budget"]["max_input_tokens"],
    ) <= fallback_audit["budget"]["max_input_tokens"]


def test_reasoning_capability_rejection_is_cached_per_endpoint_and_model():
    calls = []

    class NoReasoningCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if "reasoning_effort" in kwargs:
                raise TypeError("unexpected reasoning_effort")
            return kwargs

    client = type("Client", (), {
        "base_url": "http://reasoning-capability-cache/v1",
        "chat": type("Chat", (), {"completions": NoReasoningCompletions()})(),
    })()

    first = create_completion(
        client, "中", model="reasoning-cache-test", fallback_models=[], messages=[]
    )
    second = create_completion(
        client, "高", model="reasoning-cache-test", fallback_models=[], messages=[]
    )

    assert "reasoning_effort" not in first
    assert "reasoning_effort" not in second
    assert len(calls) == 3
    assert ["reasoning_effort" in call for call in calls] == [True, False, False]


def test_non_reasoning_capability_error_is_not_retried_without_reasoning():
    class ResponseFormatFailure:
        def __init__(self):
            self.calls = 0

        def create(self, **_kwargs):
            self.calls += 1
            raise TypeError("response_format json_schema is unsupported parameter")

    completions = ResponseFormatFailure()
    client = type("Client", (), {
        "base_url": "http://response-format-no-duplicate-retry/v1",
        "chat": type("Chat", (), {"completions": completions})(),
    })()

    with pytest.raises(TypeError, match="response_format"):
        create_completion(
            client,
            "中",
            model="response-format-no-retry",
            fallback_models=[],
            messages=[],
            response_format={"type": "json_object"},
        )
    assert completions.calls == 1


def test_tool_contract_tokens_are_counted_and_reduce_message_budget(monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_CONTEXT_TOOL_CONTEXT_TEST", "8192")
    calls = []
    audits = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return kwargs

    client = type("Client", (), {
        "base_url": "http://tool-context-budget/v1",
        "chat": type("Chat", (), {"completions": Completions()})(),
    })()
    messages = [
        {"role": "user", "content": "早" * 700},
        {"role": "assistant", "content": "舊" * 200},
        {"role": "user", "content": "新" * 700},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "large_contract",
            "description": "x" * 4_000,
            "parameters": {"type": "object", "properties": {}},
        },
    }]

    result = create_completion(
        client,
        "中",
        model="tool-context-test",
        fallback_models=[],
        messages=messages,
        tools=tools,
        context_update=audits.append,
    )

    assert result["model"] == "tool-context-test"
    assert len(calls[0]["messages"]) == 1
    assert calls[0]["messages"][0]["content"] == "新" * 700
    assert audits[0]["request_contract_estimated_tokens"] > 900
    assert audits[0]["final_estimated_tokens"] <= audits[0]["budget"]["max_input_tokens"]


def _wait_for_ticket_count(database, count):
    for _ in range(200):
        with sqlite3.connect(database) as connection:
            found = connection.execute("SELECT COUNT(*) FROM model_queue_tickets").fetchone()[0]
        if found >= count:
            return
        time.sleep(0.01)
    raise AssertionError(f"expected {count} queued model tickets, found {found}")


def test_global_queue_does_not_hide_interactive_request_behind_local_document(tmp_path, monkeypatch):
    database = tmp_path / "priority.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    blocker = _CrossProcessModelLease(service_key="endpoint")
    blocker.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
    gate = _ModelServiceQueue("endpoint")
    acquired = []

    def contend(label, priority):
        lease = gate.acquire(priority, None, None)
        acquired.append(label)
        gate.release(lease)

    document = threading.Thread(target=contend, args=("document", MODEL_PRIORITY_DOCUMENT))
    interactive = threading.Thread(target=contend, args=("interactive", MODEL_PRIORITY_INTERACTIVE))
    document.start()
    _wait_for_ticket_count(database, 1)
    interactive.start()
    _wait_for_ticket_count(database, 2)
    blocker.release()
    document.join(timeout=3)
    interactive.join(timeout=3)
    assert acquired == ["interactive", "document"]


def test_global_queue_enforces_shared_multi_slot_capacity(tmp_path, monkeypatch):
    database = tmp_path / "capacity.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    gate = _ModelServiceQueue("endpoint")
    first = gate.acquire(MODEL_PRIORITY_STANDARD, None, None, capacity=2)
    second = gate.acquire(MODEL_PRIORITY_STANDARD, None, None, capacity=2)
    third_acquired = threading.Event()
    third_holder = []

    def acquire_third():
        lease = gate.acquire(MODEL_PRIORITY_INTERACTIVE, None, None, capacity=2)
        third_holder.append(lease)
        third_acquired.set()

    thread = threading.Thread(target=acquire_third)
    thread.start()
    _wait_for_ticket_count(database, 1)
    assert not third_acquired.wait(timeout=0.2)

    gate.release(first)
    assert third_acquired.wait(timeout=3)
    with sqlite3.connect(database) as connection:
        active = connection.execute(
            "SELECT COUNT(*) FROM model_service_leases WHERE service_key='endpoint'"
        ).fetchone()[0]
    assert active == 2

    gate.release(second)
    gate.release(third_holder[0])
    thread.join(timeout=2)


def test_deleted_model_ticket_is_recreated_instead_of_waiting_forever(tmp_path, monkeypatch):
    database = tmp_path / "ticket-rebuild.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    blocker = _CrossProcessModelLease(service_key="endpoint")
    blocker.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
    waiter = _CrossProcessModelLease(service_key="endpoint")
    acquired = threading.Event()

    def wait_for_lease():
        waiter.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
        acquired.set()

    thread = threading.Thread(target=wait_for_lease)
    thread.start()
    _wait_for_ticket_count(database, 1)
    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM model_queue_tickets")
    time.sleep(waiter.POLL_SECONDS * 2)
    _wait_for_ticket_count(database, 1)
    blocker.release()
    assert acquired.wait(timeout=3)
    waiter.release()
    thread.join(timeout=2)


def test_priority_aging_allows_old_document_request_to_progress(tmp_path, monkeypatch):
    database = tmp_path / "aging.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    monkeypatch.setattr(_CrossProcessModelLease, "AGING_INTERVAL_SECONDS", 0.05)
    monkeypatch.setattr(_CrossProcessModelLease, "AGING_STEP", 50)
    monkeypatch.setattr(_CrossProcessModelLease, "POLL_SECONDS", 0.02)
    blocker = _CrossProcessModelLease(service_key="endpoint")
    blocker.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
    gate = _ModelServiceQueue("endpoint")
    acquired = []

    def contend(label, priority):
        lease = gate.acquire(priority, None, None)
        acquired.append(label)
        gate.release(lease)

    old_document = threading.Thread(target=contend, args=("document", MODEL_PRIORITY_DOCUMENT))
    old_document.start()
    _wait_for_ticket_count(database, 1)
    time.sleep(0.12)
    interactive = threading.Thread(target=contend, args=("interactive", MODEL_PRIORITY_INTERACTIVE))
    interactive.start()
    _wait_for_ticket_count(database, 2)
    blocker.release()
    old_document.join(timeout=3)
    interactive.join(timeout=3)
    assert acquired[0] == "document"


def test_default_aging_promotes_document_after_four_minutes(tmp_path, monkeypatch):
    database = tmp_path / "default-aging.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    blocker = _CrossProcessModelLease(service_key="endpoint")
    blocker.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
    gate = _ModelServiceQueue("endpoint")
    acquired = []

    def contend(label, priority):
        lease = gate.acquire(priority, None, None)
        acquired.append(label)
        gate.release(lease)

    document = threading.Thread(target=contend, args=("document", MODEL_PRIORITY_DOCUMENT))
    document.start()
    _wait_for_ticket_count(database, 1)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE model_queue_tickets SET created_at=? WHERE priority=?",
            (time.time() - 241, MODEL_PRIORITY_DOCUMENT),
        )
    interactive = threading.Thread(target=contend, args=("interactive", MODEL_PRIORITY_INTERACTIVE))
    interactive.start()
    _wait_for_ticket_count(database, 2)
    blocker.release()
    document.join(timeout=3)
    interactive.join(timeout=3)
    assert acquired == ["document", "interactive"]


def test_lease_heartbeat_detects_that_owner_was_fenced_out(tmp_path, monkeypatch):
    database = tmp_path / "lost-lease.sqlite3"
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    monkeypatch.setattr(_CrossProcessModelLease, "LEASE_SECONDS", 0.2)
    lease = _CrossProcessModelLease(service_key="endpoint")
    lease.acquire(priority=MODEL_PRIORITY_STANDARD, cancelled=None, queue_update=None)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "DELETE FROM model_service_leases WHERE service_key='endpoint'"
        )
    for _ in range(100):
        if lease.lost:
            break
        time.sleep(0.01)
    assert lease.lost is True
    lease.release()


def test_release_database_error_never_masks_successful_response(tmp_path, monkeypatch):
    database = tmp_path / "release-error.sqlite3"
    lease = _CrossProcessModelLease(database=database, service_key="endpoint")
    lease.service_key = "endpoint"
    lease._stop = threading.Event()

    def fail_connect():
        raise sqlite3.OperationalError("disk unavailable")

    monkeypatch.setattr(lease, "_connect", fail_connect)
    lease.release()  # must not raise
    assert "disk unavailable" in lease.release_error


def test_concurrent_legacy_model_queue_migration_is_safe(tmp_path, monkeypatch):
    from src.bdbu_agent import llm_client

    database = tmp_path / "legacy-queue.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE model_queue_tickets(
                ticket_id TEXT PRIMARY KEY,service_key TEXT NOT NULL,
                priority INTEGER NOT NULL,sequence_ns INTEGER NOT NULL,
                touched_at REAL NOT NULL
            )"""
        )
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(database))
    llm_client._initialized_queue_databases.discard(database.resolve())
    errors = []
    barrier = threading.Barrier(4)

    def initialize():
        try:
            barrier.wait(timeout=2)
            _CrossProcessModelLease(service_key="endpoint")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=initialize) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert errors == []
    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute(
            "PRAGMA table_info(model_queue_tickets)"
        )}
    assert "created_at" in columns


def test_legacy_single_slot_lease_table_migrates_to_composite_key(tmp_path):
    from src.bdbu_agent import llm_client

    database = tmp_path / "legacy-lease.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """CREATE TABLE model_queue_tickets(
                ticket_id TEXT PRIMARY KEY,service_key TEXT NOT NULL,
                priority INTEGER NOT NULL,sequence_ns INTEGER NOT NULL,
                touched_at REAL NOT NULL,created_at REAL
            )"""
        )
        connection.execute(
            """CREATE TABLE model_service_leases(
                service_key TEXT PRIMARY KEY,owner TEXT NOT NULL,
                expires_at REAL NOT NULL
            )"""
        )
        connection.execute(
            "INSERT INTO model_service_leases VALUES('endpoint','legacy-owner',?)",
            (time.time() + 60,),
        )
    llm_client._initialized_queue_databases.discard(database.resolve())

    _CrossProcessModelLease(database=database, service_key="endpoint", capacity=2)

    with sqlite3.connect(database) as connection:
        primary_key = {
            row[1]: int(row[5])
            for row in connection.execute("PRAGMA table_info(model_service_leases)")
        }
        preserved = connection.execute(
            "SELECT owner FROM model_service_leases WHERE service_key='endpoint'"
        ).fetchone()
    assert primary_key == {"service_key": 1, "owner": 2, "expires_at": 0}
    assert preserved == ("legacy-owner",)


def test_model_queue_initialization_releases_database_file(tmp_path):
    database = tmp_path / "deletable-queue.sqlite3"
    _CrossProcessModelLease(database=database, service_key="endpoint")
    database.unlink()
    assert not database.exists()


def test_model_queue_reinitializes_replaced_database_at_cached_path(tmp_path):
    database = tmp_path / "replaced-queue.sqlite3"
    _CrossProcessModelLease(database=database, service_key="endpoint")
    database.unlink()
    database.touch()

    _CrossProcessModelLease(database=database, service_key="endpoint")
    with sqlite3.connect(database) as connection:
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
    assert {"model_queue_tickets", "model_service_leases"} <= tables
