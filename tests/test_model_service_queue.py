import threading
import time

from src.bdbu_agent.llm_client import create_completion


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
