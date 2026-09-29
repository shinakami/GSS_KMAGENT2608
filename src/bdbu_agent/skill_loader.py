"""Manifest-only, bounded Skill loading. No script execution or link traversal."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import yaml

SKILLS_ROOT = Path(__file__).resolve().parents[2] / "skills"
MAX_SKILLS = 3
RUNTIME_CONTRACT = "references/runtime-contract.md"


def _read(root: Path, relative: str, *, limit: int = 100_000) -> str:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Skill 檔案不存在或超出受控目錄：{relative}")
    if path.stat().st_size > limit:
        raise ValueError(f"Skill 檔案超出大小限制：{relative}")
    return path.read_text(encoding="utf-8-sig")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_manifest(root: Path = SKILLS_ROOT) -> dict:
    data = json.loads(_read(root, "manifest.json"))
    if data.get("schema_version") != 1 or not isinstance(data.get("skills"), list):
        raise ValueError("不支援的 Skill manifest 格式")
    if data.get("runtime_contract") != RUNTIME_CONTRACT:
        raise ValueError("Skill 僅允許固定共用 runtime contract")
    if not isinstance(data.get("pack_version"), str) or not data["pack_version"]:
        raise ValueError("Skill pack_version 不可為空")
    names = set()
    for entry in data["skills"]:
        name = entry.get("name", "")
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) >= 64 or name in names:
            raise ValueError("Skill 名稱無效或重複")
        names.add(name)
        if entry.get("path") != f"{name}/SKILL.md":
            raise ValueError("Skill 名稱、資料夾與登錄路徑必須一致")
        if entry.get("status") not in {"draft_for_evaluation", "published", "disabled"}:
            raise ValueError("Skill 狀態不受支援")
        if not all(isinstance(entry.get(key), str) and entry[key] for key in ("title", "version", "description", "category")):
            raise ValueError("Skill manifest 缺少必要說明")
        for key in ("tools", "procedure", "acceptance"):
            if not isinstance(entry.get(key), list) or not all(isinstance(item, str) for item in entry[key]):
                raise ValueError(f"Skill manifest 的 {key} 必須為字串清單")
    return data


@dataclass(frozen=True)
class Skill:
    id: str
    title: str
    version: str
    tools: tuple[str, ...]
    procedure: tuple[str, ...]
    acceptance: tuple[str, ...]
    description: str
    status: str
    body: str
    runtime_contract: str
    skill_sha256: str
    contract_sha256: str
    pack_version: str

    def prompt(self) -> str:
        return self.body + "\n\n" + self.runtime_contract


@dataclass(frozen=True)
class SkillSelection:
    skills: tuple[Skill, ...]

    def prompt(self) -> str:
        if not self.skills:
            return ""
        return "\n\n".join(skill.body for skill in self.skills) + "\n\n" + self.skills[0].runtime_contract


def load_skills(names: list[str], *, root: Path = SKILLS_ROOT) -> SkillSelection:
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError("Skill 選取必須為名稱清單")
    if len(names) > MAX_SKILLS or len(set(names)) != len(names):
        raise ValueError("每次最多三個不重複 Skill")
    if not names:
        return SkillSelection(())
    manifest = read_manifest(root)
    entries = {entry["name"]: entry for entry in manifest["skills"]}
    if any(name not in entries for name in names):
        raise ValueError("只能載入 manifest 已登錄的 Skill 名稱")
    runtime = _read(root, RUNTIME_CONTRACT)
    if not runtime.strip():
        raise ValueError("共用 runtime contract 不可為空")
    loaded = []
    for name in names:
        entry = entries[name]
        if entry["status"] == "disabled":
            raise ValueError(f"Skill 已停用：{name}")
        text = _read(root, entry["path"])
        match = re.fullmatch(r"---\r?\n(.*?)\r?\n---\r?\n(.*)", text, re.DOTALL)
        if not match:
            raise ValueError(f"Skill 缺少 YAML frontmatter：{name}")
        metadata = yaml.safe_load(match[1])
        if not isinstance(metadata, dict) or metadata.get("name") != name or metadata.get("description") != entry["description"]:
            raise ValueError(f"Skill YAML 與 manifest 不一致：{name}")
        if not match[2].strip():
            raise ValueError(f"Skill 正文不可為空：{name}")
        loaded.append(Skill(
            id=name, title=entry["title"], version=entry["version"], tools=tuple(entry["tools"]),
            procedure=tuple(entry["procedure"]), acceptance=tuple(entry["acceptance"]),
            description=entry["description"], status=entry["status"], body=text,
            runtime_contract=runtime, skill_sha256=_digest(text), contract_sha256=_digest(runtime),
            pack_version=manifest["pack_version"],
        ))
    return SkillSelection(tuple(loaded))


def skill_catalog(root: Path = SKILLS_ROOT) -> list[dict]:
    return [{**entry, "id": entry["name"]} for entry in read_manifest(root)["skills"]]
