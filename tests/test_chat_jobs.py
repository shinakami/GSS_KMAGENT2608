import threading

from src.bdbu_agent.chat_jobs import ChatJobCancelled, cancel_chat_job, forget_chat_job, get_chat_job, start_chat_job


def test_background_job_continues_independently_of_page_run():
    release = threading.Event()
    reported = threading.Event()
    completed = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        report("部分回答")
        reported.set()
        assert release.wait(timeout=2)
        return {"role": "assistant", "content": "完整回答"}

    def on_complete(result):
        assert result["content"] == "完整回答"
        completed.set()

    start_chat_job("test-job", generate, on_complete)
    assert reported.wait(timeout=2)
    assert get_chat_job("test-job")["partial_text"] == "部分回答"

    release.set()
    assert completed.wait(timeout=2)
    snapshot = get_chat_job("test-job")
    assert snapshot["status"] == "complete"
    assert snapshot["result"]["content"] == "完整回答"
    forget_chat_job("test-job")


def test_background_job_can_be_cancelled_and_preserves_partial_answer():
    entered = threading.Event()
    release = threading.Event()

    def generate(report, cancelled, register_cancel_handler):
        register_cancel_handler(release.set)
        report("已產生內容")
        entered.set()
        release.wait(timeout=2)
        if cancelled():
            raise ChatJobCancelled()
        return {"role": "assistant", "content": "不應完成"}

    saved = []
    start_chat_job("cancel-job", generate, saved.append)
    assert entered.wait(timeout=2)
    assert cancel_chat_job("cancel-job") is True

    for _ in range(200):
        snapshot = get_chat_job("cancel-job")
        if snapshot["status"] == "cancelled":
            break
        threading.Event().wait(0.005)

    assert snapshot["status"] == "cancelled"
    assert saved[0]["content"] == "已產生內容\n\n（已停止生成）"
    forget_chat_job("cancel-job")
