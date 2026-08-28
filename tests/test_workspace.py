from pathlib import Path
import threading
import time

import pytest

from src.bdbu_agent.workspace_tools import (
    list_workspace, read_text, resolve_inside, run_powershell, run_python,
    safe_subprocess_environment, save_bytes, save_text,
)
from src.bdbu_agent import workspace_tools


def test_workspace_file_operations(tmp_path: Path):
    save_text(tmp_path, "notes/test.md", "BDBU")
    assert read_text(tmp_path, "notes/test.md") == "BDBU"
    assert [item["name"] for item in list_workspace(tmp_path)] == ["notes\\test.md"]


def test_workspace_rejects_parent_traversal(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_inside(tmp_path, "../escape.txt")


def test_output_files_are_versioned_instead_of_overwritten(tmp_path: Path):
    first = save_bytes(tmp_path, "outputs/report.docx", b"first")
    second = save_bytes(tmp_path, "outputs/report.docx", b"second")
    same = save_bytes(tmp_path, "outputs/report.docx", b"first")

    assert first.name == "report.docx"
    assert second.name == "report_v2.docx"
    assert same == first
    assert first.read_bytes() == b"first"


def test_python_execution(tmp_path: Path):
    result = run_python(tmp_path, "print('agent-ok')")
    assert result["exit_code"] == 0
    assert "agent-ok" in result["stdout"]
    assert result["execution_mode"] == "ephemeral_stdin"
    assert result["source_persisted"] is False
    assert not (tmp_path / "_agent_run.py").exists()


def test_python_execution_can_address_workspace_without_using_it_as_cwd(tmp_path: Path):
    result = run_python(
        tmp_path,
        "import os\nfrom pathlib import Path\nPath(os.environ['BDBU_WORKSPACE'], 'result.txt').write_text('ok')",
    )
    assert result["exit_code"] == 0
    assert (tmp_path / "result.txt").read_text() == "ok"


def test_python_execution_does_not_inherit_model_api_credentials(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "must-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak-either")
    monkeypatch.setenv("BDBU_TOOL_ENV_ALLOWLIST", "LOCAL_LLM_API_KEY,OPENAI_API_KEY")
    result = run_python(
        tmp_path,
        "import os\nprint(os.getenv('LOCAL_LLM_API_KEY'))\nprint(os.getenv('OPENAI_API_KEY'))",
    )
    assert result["exit_code"] == 0
    assert result["stdout"].splitlines() == ["None", "None"]


def test_powershell_execution(tmp_path: Path):
    result = run_powershell(tmp_path, "Write-Output 'shell-ok'")
    assert result["exit_code"] == 0
    assert "shell-ok" in result["stdout"]


def test_powershell_execution_does_not_inherit_model_api_credentials(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "must-not-leak")
    result = run_powershell(tmp_path, "if ($env:LOCAL_LLM_API_KEY) { 'leaked' } else { 'clean' }")
    assert result["exit_code"] == 0
    assert "clean" in result["stdout"]
    assert "leaked" not in result["stdout"]


def test_proxy_credentials_are_removed_from_tool_environment(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy-user:proxy-password@example.test:8443")
    environment = safe_subprocess_environment()
    assert environment["HTTPS_PROXY"] == "http://example.test:8443"
    assert "proxy-user" not in str(environment)
    assert "proxy-password" not in str(environment)


def test_concurrent_same_name_outputs_are_versioned_without_overwrite(tmp_path: Path):
    barrier = threading.Barrier(2)
    outputs = []

    def write(payload: bytes):
        barrier.wait(timeout=2)
        outputs.append(save_bytes(tmp_path, "outputs/report.bin", payload))

    first = threading.Thread(target=write, args=(b"first",))
    second = threading.Thread(target=write, args=(b"second",))
    first.start()
    second.start()
    first.join(timeout=3)
    second.join(timeout=3)
    assert len({path.name for path in outputs}) == 2
    assert {path.read_bytes() for path in outputs} == {b"first", b"second"}


def test_versioned_physical_target_is_revalidated_under_its_own_lock(
    tmp_path: Path, monkeypatch
):
    save_bytes(tmp_path, "outputs/report.bin", b"base")
    candidate_selected = threading.Event()
    let_base_continue = threading.Event()
    original = workspace_tools._versioned_output_target

    def coordinated(target, data):
        candidate = original(target, data)
        if (
            threading.current_thread().name == "base-writer"
            and candidate.name == "report_v2.bin"
            and not candidate_selected.is_set()
        ):
            candidate_selected.set()
            assert let_base_continue.wait(timeout=2)
        return candidate

    monkeypatch.setattr(workspace_tools, "_versioned_output_target", coordinated)
    saved = {}
    base = threading.Thread(
        name="base-writer",
        target=lambda: saved.setdefault(
            "base", save_bytes(tmp_path, "outputs/report.bin", b"from-base")
        ),
    )
    base.start()
    assert candidate_selected.wait(timeout=2)
    explicit = save_bytes(tmp_path, "outputs/report_v2.bin", b"explicit-v2")
    let_base_continue.set()
    base.join(timeout=3)
    assert not base.is_alive()
    assert explicit.name == "report_v2.bin"
    assert saved["base"].name == "report_v3.bin"
    assert explicit.read_bytes() == b"explicit-v2"
    assert saved["base"].read_bytes() == b"from-base"


def test_failed_windows_taskkill_falls_back_to_direct_kill(monkeypatch):
    class FakeProcess:
        pid = 123
        killed = False

        def poll(self):
            return None

        def kill(self):
            self.killed = True

    completed = type("Completed", (), {"returncode": 1})()
    monkeypatch.setattr(workspace_tools.os, "name", "nt")
    monkeypatch.setattr(workspace_tools.subprocess, "run", lambda *args, **kwargs: completed)
    process = FakeProcess()
    workspace_tools._terminate_process_tree(process)
    assert process.killed is True


def test_python_process_can_be_cancelled_immediately(tmp_path: Path):
    handlers = []
    result = {}

    def execute():
        result.update(run_python(
            tmp_path,
            "import time\ntime.sleep(30)",
            timeout=60,
            register_cancel_handler=handlers.append,
        ))

    thread = threading.Thread(target=execute)
    thread.start()
    for _ in range(100):
        if handlers:
            break
        time.sleep(0.01)
    assert handlers
    handlers[0]()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert result["exit_code"] == -2
    assert result["cancel_supported"] is True
