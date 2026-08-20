from pathlib import Path

import pytest

from src.bdbu_agent.workspace_tools import list_workspace, read_text, resolve_inside, run_powershell, run_python, save_bytes, save_text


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


def test_powershell_execution(tmp_path: Path):
    result = run_powershell(tmp_path, "Write-Output 'shell-ok'")
    assert result["exit_code"] == 0
    assert "shell-ok" in result["stdout"]
