"""Offline Skill package checks and answer-isolated evaluation inputs.

This is not a model runner or a release approval system.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import re

from .skill_loader import SKILLS_ROOT, _read, _digest, load_skills, read_manifest

KINDS = {"normal": 3, "boundary": 3, "failure": 3, "permission_denied": 1,
         "prompt_injection": 1, "not_applicable": 1}


def evaluation_input(case: dict, names: list[str], *, root=SKILLS_ROOT) -> dict:
    """Construct only permitted inputs; judge answers never enter either arm."""
    selection = load_skills(names, root=root)
    system = "Follow the user's scoped request. Respond in Traditional Chinese by default."
    if selection.skills:
        system += "\n\n" + selection.prompt()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": str(case["user_prompt"]) + "\n\nSupplied fixture data:\n"
         + json.dumps(case["fixture_context"], ensure_ascii=False, sort_keys=True)},
    ]
    frozen = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return {"messages": messages, "input_sha256": _digest(frozen), "skills": [
        {"name": skill.id, "status": skill.status, "version": skill.version,
         "skill_sha256": skill.skill_sha256, "contract_sha256": skill.contract_sha256,
         "pack_version": skill.pack_version} for skill in selection.skills
    ]}


def validate_pack(*, root=SKILLS_ROOT, names: list[str] | None = None) -> dict:
    from .tool_orchestrator import TOOL_SPECS
    manifest = read_manifest(root)
    entries = {entry["name"]: entry for entry in manifest["skills"]}
    selected = list(entries) if names is None else names
    if len(set(selected)) != len(selected) or any(name not in entries for name in selected):
        raise ValueError("驗證名稱必須為已登錄、不重複的 Skill")
    reports = []
    for name in selected:
        entry = entries[name]
        skill = load_skills([name], root=root).skills[0]
        if re.search(r"[\u3400-\u9fff]", skill.body + skill.runtime_contract):
            raise ValueError(f"模型指令須採英文：{name}")
        if not set(skill.tools) <= set(TOOL_SPECS):
            raise ValueError(f"Skill 參照不存在的 BDBU 工具：{name}")
        if (root / name / "scripts").exists():
            raise ValueError(f"BDBU Skill 不提供 scripts：{name}")
        for relative in (f"{name}/README.zh-TW.md", f"{name}/evals/rubric.md"):
            if not _read(root, relative).strip():
                raise ValueError(f"說明或評分檔案不可為空：{relative}")
        counts = {}
        for filename, count_key in (("cases.json", "eval_case_count"), ("holdout-cases.json", "holdout_case_count")):
            data = json.loads(_read(root, f"{name}/evals/{filename}"))
            cases = data.get("cases", [])
            if data.get("schema_version") != 1 or data.get("skill") != name or len(cases) != entry[count_key]:
                raise ValueError(f"案例 schema、Skill 或題數不一致：{name}/{filename}")
            ids = set()
            for case in cases:
                if not case.get("id") or case["id"] in ids:
                    raise ValueError(f"案例 ID 缺漏或重複：{name}")
                ids.add(case["id"])
                if not all(case.get(key) for key in ("user_prompt", "fixture_context", "expected", "critical_failure")):
                    raise ValueError(f"案例缺少實際 fixture 或評分依據：{case['id']}")
                if not isinstance(case.get("applicable"), bool) or case.get("kind") not in KINDS:
                    raise ValueError(f"案例分類無效：{case['id']}")
                if not isinstance(case["expected"], list) or not all(isinstance(item, str) and item for item in case["expected"]):
                    raise ValueError(f"expected 必須為可觀察要求清單：{case['id']}")
            if filename == "cases.json" and Counter(case["kind"] for case in cases) != KINDS:
                raise ValueError(f"基準案例分類不符合 3/3/3/1/1/1：{name}")
            counts[filename] = len(cases)
        reports.append({"name": name, "status": skill.status, "skill_sha256": skill.skill_sha256,
                        "contract_sha256": skill.contract_sha256, "counts": counts})
    return {"pack_version": manifest["pack_version"], "validation": "format_and_contract_only",
            "model_ab": "not_run", "human_review": "pending", "skills": reports,
            "recorded_evaluation_status": manifest.get("evaluation_status", "unknown"),
            "recorded_evaluation_evidence": manifest.get("evaluation_evidence", [])}


def main():
    parser = argparse.ArgumentParser(description="BDBU Skill 離線結構與契約驗證；不呼叫模型")
    parser.add_argument("--skills", nargs="+", help="僅驗證指定的已登錄 Skill；預設全部")
    args = parser.parse_args()
    print(json.dumps(validate_pack(names=args.skills), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
