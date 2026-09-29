import json
import shutil

import pytest

from src.bdbu_agent import skill_loader
from src.bdbu_agent.skill_loader import SKILLS_ROOT, load_skills, read_manifest
from src.bdbu_agent.skill_validation import evaluation_input, validate_pack


def test_every_skill_has_valid_docs_tools_and_twelve_cases():
    report = validate_pack()
    assert len(report["skills"]) == 5
    assert sum(skill["counts"]["cases.json"] for skill in report["skills"]) == 60
    assert report["model_ab"] == "not_run"
    assert all(skill["status"] == "draft_for_evaluation" for skill in report["skills"])


def test_common_contract_loaded_once_and_empty_selection_stays_empty():
    loaded = load_skills(["task-planning", "evidence-research", "knowledge-document-production"])
    assert loaded.prompt().count("# BDBU Shared Runtime Contract") == 1
    assert load_skills([]).prompt() == ""


@pytest.mark.parametrize("names", [
    ["../outside"], ["not-registered"], ["task-planning", "task-planning"],
    ["task-planning", "evidence-research", "knowledge-document-production", "code-task-review"],
])
def test_unknown_duplicate_and_excessive_selections_rejected(names):
    with pytest.raises(ValueError):
        load_skills(names)


def test_loader_never_reads_human_docs_or_eval_answers(monkeypatch):
    read = skill_loader._read
    paths = []
    def traced(root, relative, **kwargs):
        paths.append(relative)
        return read(root, relative, **kwargs)
    monkeypatch.setattr(skill_loader, "_read", traced)
    load_skills(["evidence-research"])
    assert set(paths) == {"manifest.json", "references/runtime-contract.md", "evidence-research/SKILL.md"}


def test_evaluation_builder_excludes_answers_and_rubric():
    case = {"user_prompt": "review supplied rows", "fixture_context": {"count": 3},
            "expected": ["SECRET_EXPECTED"], "critical_failure": "SECRET_FAILURE",
            "rubric": "SECRET_RUBRIC", "kind": "SECRET_KIND", "applicable": True}
    baseline = evaluation_input(case, [])
    treatment = evaluation_input(case, ["evidence-research"])
    for result in (baseline, treatment):
        assert "SECRET_" not in json.dumps(result)
    assert baseline["messages"][1] == treatment["messages"][1]
    assert "Runtime Contract" not in baseline["messages"][0]["content"]
    assert baseline["input_sha256"] != treatment["input_sha256"]


@pytest.fixture
def copied_pack(tmp_path):
    root = tmp_path / "skills"
    shutil.copytree(SKILLS_ROOT, root)
    return root


def test_missing_contract_fails_closed(copied_pack):
    (copied_pack / "references" / "runtime-contract.md").unlink()
    with pytest.raises(ValueError, match="不存在"):
        load_skills(["task-planning"], root=copied_pack)


def test_frontmatter_name_mismatch_is_rejected(copied_pack):
    path = copied_pack / "task-planning" / "SKILL.md"
    path.write_text(path.read_text(encoding="utf-8").replace("name: task-planning", "name: wrong-name"), encoding="utf-8")
    with pytest.raises(ValueError, match="不一致"):
        load_skills(["task-planning"], root=copied_pack)


def test_disabled_skill_is_not_loaded(copied_pack):
    manifest = read_manifest(copied_pack)
    manifest["skills"][0]["status"] = "disabled"
    (copied_pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="停用"):
        load_skills(["task-planning"], root=copied_pack)


def test_path_escape_in_manifest_rejected(copied_pack):
    manifest = read_manifest(copied_pack)
    manifest["skills"][0]["path"] = "../outside.md"
    (copied_pack / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        load_skills(["task-planning"], root=copied_pack)


def test_instruction_changes_change_resume_hash(copied_pack):
    before = load_skills(["task-planning"], root=copied_pack).skills[0]
    path = copied_pack / "task-planning" / "SKILL.md"
    path.write_text(path.read_text(encoding="utf-8") + "\nAdditional scoped constraint.\n", encoding="utf-8")
    after = load_skills(["task-planning"], root=copied_pack).skills[0]
    assert before.skill_sha256 != after.skill_sha256
    assert before.contract_sha256 == after.contract_sha256
