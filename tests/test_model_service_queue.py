import threading
import time

from src.bdbu_agent.llm_client import (
    MODEL_PRIORITY_DOCUMENT,
    MODEL_PRIORITY_INTERACTIVE,
    create_completion,
    _CrossProcessModelLease,
)


def test_model_service_gate_serializes_only_active_streams():
    first_inside = threading.Event()
    release_first = threading.Event()
    second_created = threading.Event()

    class StreamingCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1
            call_no = self.calls
            if call_no == 2:
                second_created.set()

            def events():
                if call_no == 1:
                    first_inside.set()
                    assert release_first.wait(timeout=2)
                yield call_no

            return events()

    completions = StreamingCompletions()

    class Client:
        base_url = "http://shared-model-service/v1"
        chat = type("Chat", (), {"completions": completions})()

    first = threading.Thread(
        target=lambda: list(create_completion(Client(), "中", stream=True, model="m", messages=[]))
    )
    second = threading.Thread(
        target=lambda: list(create_completion(Client(), "中", stream=True, model="m", messages=[]))
    )
    first.start()
    assert first_inside.wait(timeout=2)
    second.start()
    time.sleep(0.05)
    assert not second_created.is_set()
    release_first.set()
    first.join(timeout=2)
    second.join(timeout=2)
    assert second_created.is_set()


def test_queued_model_request_can_be_cancelled_before_service_call():
    first_inside = threading.Event()
    release_first = threading.Event()
    cancelled = threading.Event()
    second_finished = threading.Event()
    errors = []

    class StreamingCompletions:
        def __init__(self):
            self.calls = 0

        def create(self, **kwargs):
            self.calls += 1

            def events():
                first_inside.set()
                assert release_first.wait(timeout=2)
                yield 1

            return events()

    completions = StreamingCompletions()

    class Client:
        base_url = "http://cancel-model-service/v1"
        chat = type("Chat", (), {"completions": completions})()

    first = threading.Thread(
        target=lambda: list(create_completion(Client(), "中", stream=True, model="m", messages=[]))
    )

    def run_second():
        try:
            create_completion(
                Client(), "中", cancelled=cancelled.is_set, stream=False, model="m", messages=[]
            )
        except Exception as exc:
            errors.append(exc)
        finally:
            second_finished.set()

    first.start()
    assert first_inside.wait(timeout=2)
    second = threading.Thread(target=run_second)
    second.start()
    cancelled.set()
    assert second_finished.wait(timeout=2)
    assert isinstance(errors[0], InterruptedError)
    assert completions.calls == 1
    release_first.set()
    first.join(timeout=2)
    second.join(timeout=2)


def test_interactive_request_jumps_ahead_of_queued_document_request():
    first_inside = threading.Event()
    release_first = threading.Event()
    document_queued = threading.Event()
    call_order = []

    class StreamingCompletions:
        def create(self, **kwargs):
            label = kwargs["messages"][0]["content"]
            call_order.append(label)

            def events():
                if label == "active":
                    first_inside.set()
                    assert release_first.wait(timeout=2)
                yield label

            return events()

    completions = StreamingCompletions()

    class Client:
        base_url = "http://priority-model-service/v1"
        chat = type("Chat", (), {"completions": completions})()

    def run(label, priority, queue_update=None):
        list(create_completion(
            Client(), "中", priority=priority, queue_update=queue_update,
            stream=True, model="m", messages=[{"role": "user", "content": label}],
        ))

    active = threading.Thread(target=run, args=("active", MODEL_PRIORITY_DOCUMENT))
    document = threading.Thread(
        target=run,
        args=("document", MODEL_PRIORITY_DOCUMENT, lambda *_: document_queued.set()),
    )
    interactive = threading.Thread(target=run, args=("interactive", MODEL_PRIORITY_INTERACTIVE))
    active.start()
    assert first_inside.wait(timeout=2)
    document.start()
    assert document_queued.wait(timeout=2)
    interactive.start()
    time.sleep(0.05)
    release_first.set()
    for thread in (active, document, interactive):
        thread.join(timeout=2)

    assert call_order == ["active", "interactive", "document"]


def test_cross_process_lease_serializes_independent_queue_instances(tmp_path):
    database = tmp_path / "model-queue.sqlite3"
    first = _CrossProcessModelLease(database, service_key="endpoint")
    second = _CrossProcessModelLease(database, service_key="endpoint")
    first.acquire(priority=50, cancelled=None, queue_update=None)
    acquired = threading.Event()

    def wait_for_second():
        second.acquire(priority=50, cancelled=None, queue_update=None)
        acquired.set()

    thread = threading.Thread(target=wait_for_second)
    thread.start()
    time.sleep(0.2)
    assert not acquired.is_set()
    first.release()
    assert acquired.wait(timeout=2)
    second.release()
    thread.join(timeout=2)


def test_queue_reports_exact_wait_on_acquisition_without_false_busy_notice(tmp_path, monkeypatch):
    monkeypatch.setattr(_CrossProcessModelLease, "POLL_SECONDS", 0.01)
    database = tmp_path / "queue-duration.sqlite3"
    blocker = _CrossProcessModelLease(database, service_key="endpoint")
    waiter = _CrossProcessModelLease(database, service_key="endpoint")
    blocker.acquire(priority=MODEL_PRIORITY_DOCUMENT, cancelled=None, queue_update=None)
    updates = []
    finished = threading.Event()

    def run_waiter():
        waiter.acquire(
            priority=MODEL_PRIORITY_DOCUMENT,
            cancelled=None,
            queue_update=lambda position, waited: updates.append((position, waited)),
        )
        finished.set()

    thread = threading.Thread(target=run_waiter)
    thread.start()
    time.sleep(0.08)
    blocker.release()
    assert finished.wait(timeout=2)
    waiter.release()
    thread.join(timeout=2)
    assert len(updates) == 1
    assert updates[0][0] == 0
    assert updates[0][1] >= 0.06
