"""Durable execution plan and safe round checkpoints for the Agent executor.

Checkpoints contain local conversation/tool results, not client configuration.
An interrupted tool dispatch is ambiguous and MUST NOT be replayed automatically.
"""
from __future__ import annotations

import hashlib
import json
import time
from copy import deepcopy
from contextlib import contextmanager
import os
from pathlib import Path

from .sqlite_utils import sqlite_connection


class PlanStore:
    def __init__(self, workspace: Path):
        self.path = Path(workspace) / ".agent_runtime.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite_connection(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, data TEXT NOT NULL)")
            columns = {row[1] for row in db.execute("PRAGMA table_info(runs)")}
            if "summary" not in columns:
                db.execute("ALTER TABLE runs ADD COLUMN summary TEXT")

    def load(self, run_id: str) -> dict | None:
        with sqlite_connection(self.path) as db:
            row = db.execute("SELECT data FROM runs WHERE id=?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, data: dict) -> None:
        data["updated_at"] = time.time()
        with sqlite_connection(self.path) as db:
            db.execute("INSERT INTO runs(id,data,summary) VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,summary=excluded.summary",
                       (data["id"], json.dumps(data, ensure_ascii=False), json.dumps(public_plan(data), ensure_ascii=False)))

    def latest(self) -> dict | None:
        with sqlite_connection(self.path) as db:
            row = db.execute("SELECT summary FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()
            if row and row[0] is None:
                data = json.loads(db.execute("SELECT data FROM runs ORDER BY rowid DESC LIMIT 1").fetchone()[0])
                return public_plan(data)
        return json.loads(row[0]) if row else None


def execution_fingerprint(context, model: str) -> str:
    from .tool_orchestrator import TOOL_CONTRACT_VERSION
    from .skill_registry import select_skill
    skill = context.skill_snapshot or select_skill(context.task, templates=bool(context.docx_templates))
    # A resume must not silently change authority, model, task, or template bytes.
    payload = {
        "task": context.task, "model": model, "workspace": str(context.workspace.resolve()),
        "full_access": context.full_access, "computer": context.computer_use_enabled,
        "web": context.web_enabled, "knowledge": context.knowledge_enabled,
        "tools": sorted(context.allowed_tools) if context.allowed_tools is not None else None,
        "templates": [{"name": t["name"], "sha256": hashlib.sha256(t["data"]).hexdigest()} for t in context.docx_templates],
        "contract": TOOL_CONTRACT_VERSION, "skill": [skill.id, skill.version],
        "skill_sha256": skill.skill_sha256, "runtime_contract_sha256": skill.contract_sha256,
        "mcp": context.mcp_servers,
        "policy": context.execution_policy_key,
        "document_strategy": context.document_strategy,
        "expected_deliverables": context.expected_deliverables,
        "base_url": str(getattr(context.client, "base_url", "")),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@contextmanager
def execution_lease(workspace: Path):
    """Cross-process nonblocking lease; the OS releases it after a crash."""
    Path(workspace).mkdir(parents=True, exist_ok=True)
    with (Path(workspace) / ".agent_execution.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("此任務工作區已有執行中的 Agent，請等待或先取消") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def new_plan(run_id: str, context, model: str, skill) -> dict:
    return {
        "id": run_id, "version": 1, "task": context.task, "skill_id": skill.id, "skill_version": skill.version,
        "skill_status": skill.status, "skill_sha256": skill.skill_sha256,
        "runtime_contract_sha256": skill.contract_sha256, "skill_pack_version": skill.pack_version,
        "fingerprint": execution_fingerprint(context, model), "status": "running",
        "steps": [
            {"id": "prepare", "title": "確認需求、技能與授權工具", "depends_on": [], "status": "complete"},
            {"id": "execute", "title": "執行工具並局部修正", "depends_on": ["prepare"], "status": "running"},
            {"id": "verify", "title": "核對回答、產物與 QA", "depends_on": ["execute"], "status": "pending"},
        ],
        "acceptance": list(skill.acceptance), "procedure": list(skill.procedure),
        "attempts": [], "checkpoint": None, "dispatch_in_flight": False,
        "work_items": [], "plan_revision": 0,
    }


def resume_allowed(plan: dict, context, model: str) -> None:
    if plan.get("version") != 1 or plan.get("fingerprint") != execution_fingerprint(context, model):
        raise ValueError("任務條件或權限已變更，請建立新任務執行，不可直接續跑")
    if plan.get("status") == "complete":
        raise ValueError("任務已完成，不可重播已完成工作")
    if plan.get("dispatch_in_flight"):
        raise ValueError("中斷時工具結果不確定；請先檢查產物，再以新訊息決定下一步，禁止自動重播")
    if not plan.get("checkpoint"):
        raise ValueError("尚無可安全恢復的檢查點")
    for artifact in plan["checkpoint"].get("artifacts", []):
        path = Path(artifact.get("saved_to") or "").resolve()
        if not path.is_relative_to(context.workspace.resolve()) or not path.is_file() or not artifact.get("sha256"):
            raise ValueError("先前產物不存在或無法驗證，請先檢查產物再建立新執行")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != artifact["sha256"]:
            raise ValueError("先前產物已變更，不可直接續跑")


def public_plan(plan: dict) -> dict:
    result = {key: value for key, value in plan.items() if key not in {"checkpoint", "fingerprint"}}
    result["checkpoint_available"] = bool(plan.get("checkpoint") or plan.get("checkpoint_available"))
    return result


def update_work_plan(plan: dict, raw_steps: str) -> dict:
    """Validate a bounded DAG; completed work cannot be silently rewritten.

Reported completion is a model claim, not a substitute for artifact QA.
"""
    from jsonschema import Draft202012Validator
    schema = {
        "type": "array", "minItems": 1, "maxItems": 12,
        "items": {"type": "object", "additionalProperties": False,
            "required": ["id", "title", "depends_on", "acceptance", "status", "evidence"],
            "properties": {
                "id": {"type": "string", "pattern": "^[a-zA-Z0-9_-]{1,40}$"},
                "title": {"type": "string", "minLength": 1, "maxLength": 200},
                "acceptance": {"type": "string", "minLength": 1, "maxLength": 1000},
                "depends_on": {"type": "array", "items": {"type": "string"}, "uniqueItems": True},
                "status": {"enum": ["pending", "running", "reported_complete", "blocked"]},
                "evidence": {"type": "string", "maxLength": 2000},
            }},
    }
    steps = json.loads(raw_steps)
    if not Draft202012Validator(schema).is_valid(steps):
        raise ValueError("計畫需 1–12 步，每步包含 id/title/depends_on/acceptance/status/evidence")
    ids = {step["id"] for step in steps}
    if len(ids) != len(steps):
        raise ValueError("計畫步驟 ID 不可重複")
    by_id = {step["id"]: step for step in steps}
    visited, visiting = set(), set()
    def visit(step_id):
        if step_id in visiting:
            raise ValueError("計畫依賴不可形成循環")
        if step_id in visited:
            return
        visiting.add(step_id)
        for dependency in by_id[step_id]["depends_on"]:
            if dependency not in ids:
                raise ValueError("計畫依賴指向不存在的步驟")
            visit(dependency)
        visiting.remove(step_id)
        visited.add(step_id)
    for step in steps:
        visit(step["id"])
        if step["status"] in {"running", "reported_complete"} and any(
            by_id[dep]["status"] != "reported_complete" for dep in step["depends_on"]
        ):
            raise ValueError("前置步驟未完成，不可執行後續步驟")
        if step["status"] == "reported_complete" and not step["evidence"].strip():
            raise ValueError("宣告完成需具體證據；仍會另行檢查產物 QA")
    if sum(step["status"] == "running" for step in steps) > 1:
        raise ValueError("每次只允許一個執行中的計畫步驟")
    old_steps = plan.get("work_items", [])
    for old in old_steps:
        if old["status"] == "reported_complete" and by_id.get(old["id"]) != old:
            raise ValueError("不可改寫或移除已完成步驟；修復請新增後續步驟")
    plan["work_items"] = steps
    plan["plan_revision"] = plan.get("plan_revision", 0) + 1
    return {"revision": plan["plan_revision"], "steps": steps,
            "completion_semantics": "reported_complete 是模型回報，非系統 QA 通過"}


def checkpoint(context, messages: list[dict], *, native: bool, next_round: int) -> None:
    from .tool_orchestrator import redact_tool_arguments, parse_tool_calls
    plan = context.runtime_plan
    if plan is None:
        return
    for artifact in context.artifacts:
        if isinstance(artifact.get("data"), bytes) and not artifact.get("sha256"):
            artifact["sha256"] = hashlib.sha256(artifact["data"]).hexdigest()
            artifact["size"] = len(artifact["data"])
    history = deepcopy(messages)
    for message in history:
        if message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls", []):
            function = call.get("function", {})
            try:
                function["arguments"] = json.dumps(redact_tool_arguments(
                    function.get("name", ""), json.loads(function.get("arguments") or "{}")))
            except (ValueError, TypeError):
                function["arguments"] = "{}"
        if isinstance(message.get("content"), str):
            try:
                calls = parse_tool_calls(message["content"])
            except (ValueError, TypeError):
                calls = []
            if calls:
                message["content"] = "先前已執行的工具（敏感輸入省略）：" + json.dumps([
                    {"name": call["name"], "arguments": redact_tool_arguments(call["name"], call["arguments"])}
                    for call in calls
                ], ensure_ascii=False)
    def serializable(value):
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items() if not isinstance(item, bytes)}
        if isinstance(value, list):
            return [serializable(item) for item in value if not isinstance(item, bytes)]
        if isinstance(value, Path):
            return str(value)
        return value
    plan["checkpoint"] = serializable({
        "messages": history, "native": native, "next_round": next_round,
        "artifacts": context.artifacts, "sources": context.sources,
        "trace": context.trace, "research_plans": context.research_plans,
        "local_data_read": context.local_data_read,
        "computer_result": context.computer_result,
        "knowledge_chunks": context.knowledge_chunks,
    })
    plan["dispatch_in_flight"] = False
    PlanStore(context.workspace).save(plan)
