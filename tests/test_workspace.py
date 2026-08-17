from pathlib import Path

import pytest

from src.bdbu_agent.workspace_tools import list_workspace, read_text, resolve_inside, run_powershell, run_python, save_text


def test_workspace_file_operations(tmp_path: Path):
    save_text(tmp_path, "notes/test.md", "BDBU")
    assert read_text(tmp_path, "notes/test.md") == "BDBU"
    assert [item["name"] for item in list_workspace(tmp_path)] == ["notes\\test.md"]


def test_workspace_rejects_parent_traversal(tmp_path: Path):
    with pytest.raises(ValueError):
        resolve_inside(tmp_path, "../escape.txt")


def test_python_execution(tmp_path: Path):
    result = run_python(tmp_path, "print('agent-ok')")
    assert result["exit_code"] == 0
    assert "agent-ok" in result["stdout"]


def test_powershell_execution(tmp_path: Path):
    result = run_powershell(tmp_path, "Write-Output 'shell-ok'")
    assert result["exit_code"] == 0
    assert "shell-ok" in result["stdout"]
