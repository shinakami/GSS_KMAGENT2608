"""Unified, permission-aware tools for the BDBU Agent loop."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from openai import OpenAI

from .artifact_builder import EXTENSION_TO_FORMAT, FORMAT_INFO
from .artifact_service import ArtifactRequest, ArtifactService
from .chat_jobs import ChatJobCancelled, emit_progress
from .computer_use import run_computer_task
from .document_loader import extract_text
from .office_toolchain import extract_docx_section_map
from .web_search import research_web, sources_as_context
from .workspace_tools import (
    list_workspace, read_text, resolve_inside, run_powershell, run_python,
    save_text_path,
)
from .knowledge_index import shared_knowledge_index


class ToolApprovalRequired(PermissionError):
    def __init__(self, request: dict):
        super().__init__(str(request.get("summary") or "需要使用者核准"))
        self.request = request


@dataclass
class ToolContext:
    client: OpenAI
    model: str
    reasoning_level: str
    task: str
    workspace: Path
    kb_dir: Path
    knowledge_enabled: bool
    web_enabled: bool
    full_access: bool
    computer_use_enabled: bool
    computer_use_max_steps: int
    report: Callable[[str], None]
    cancelled: Callable[[], bool]
    register_cancel_handler: Callable[[Callable[[], None]], None]
    request_approval: Callable[[dict], bool] | None = None
    source_registrar: Callable[[list[dict]], list[dict]] | None = None
    docx_templates: list[dict] = field(default_factory=list)
    web_mode: str = "deep"
    knowledge_retrieval_mode: str = "off"
    allowed_tools: set[str] | None = None
    artifacts: list[dict] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    research_plans: list[dict] = field(default_factory=list)
    computer_result: dict | None = None
    local_data_read: bool = False


TOOL_SPECS = {
    "knowledge_search": "搜尋本機知識庫。參數：query、top_k(1-30)。",
    "web_search": "規劃並執行多查詢網路研究，讀取網頁全文、配置永久來源 ID 並評分品質。參數：queries（1 至 8 組不同查詢；複雜題目至少 3 組）。",
    "list_files": "列出工作區檔案。參數：path，預設為工作區。",
    "read_file": "讀取文字、PDF、DOCX、XLSX 等檔案。參數：path。",
    "write_text_file": "在允許路徑建立文字或程式檔。參數：path、content。",
    "run_python": "以 stdin 在隔離暫存目錄執行 Python，不保存原始碼；需要永久輸出時使用 BDBU_WORKSPACE 環境變數。參數：code、cwd、timeout。需要完整存取。",
    "run_powershell": "在本機執行 PowerShell。參數：command、cwd、timeout。需要完整存取。",
    "create_file": "建立可下載文件。參數：name、format(docx/pdf/xlsx/pptx/md/txt/html/csv/json/png/zip)、content。",
    "computer_use": "查看螢幕並操作桌面。參數：task。需要完整存取及使用者逐次確認。",
}


def available_tools(context: ToolContext) -> dict[str, str]:
    names = {"list_files", "read_file", "write_text_file", "create_file"}
    if context.knowledge_enabled:
        names.add("knowledge_search")
    if context.web_enabled:
        names.add("web_search")
    if context.full_access:
        names.update({"run_python", "run_powershell"})
    if context.full_access and context.computer_use_enabled:
        names.add("computer_use")
    if context.allowed_tools is not None:
        names.intersection_update(context.allowed_tools)
    tools = {name: TOOL_SPECS[name] for name in sorted(names)}
    if context.docx_templates and "create_file" in tools:
        template_descriptions = []
        for template in context.docx_templates[:4]:
            sections = extract_docx_section_map(template["data"], max_sections=80)
            anchors = ", ".join(f"[[SECTION:{item['section_id']}]]" for item in sections)
            template_descriptions.append(f"{template['name']}: {anchors}")
        tools["create_file"] += (
            " Uploaded DOCX templates are authoritative. For DOCX/PDF output, pass template=name "
            "and place the listed section markers on separate lines; the system will preserve the "
            "template and convert DOCX to PDF locally. Templates: " + " | ".join(template_descriptions)
        )
    return tools


_TOOL_PARAMETERS: dict[str, dict] = {
    "knowledge_search": {
        "properties": {"query": {"type": "string"}, "top_k": {"type": ["integer", "null"]}},
        "required": ["query", "top_k"],
    },
    "web_search": {
        "properties": {
            "query": {"type": ["string", "null"]},
            "queries": {"type": ["array", "null"], "items": {"type": "string"}},
        },
        "required": ["query", "queries"],
    },
    "list_files": {"properties": {"path": {"type": "string"}}, "required": ["path"]},
    "read_file": {"properties": {"path": {"type": "string"}}, "required": ["path"]},
    "write_text_file": {
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    "run_python": {
        "properties": {
            "code": {"type": "string"}, "cwd": {"type": ["string", "null"]},
            "timeout": {"type": ["integer", "null"]},
        },
        "required": ["code", "cwd", "timeout"],
    },
    "run_powershell": {
        "properties": {
            "command": {"type": "string"}, "cwd": {"type": ["string", "null"]},
            "timeout": {"type": ["integer", "null"]},
        },
        "required": ["command", "cwd", "timeout"],
    },
    "create_file": {
        "properties": {
            "name": {"type": "string"}, "format": {"type": "string"},
            "content": {"type": "string"}, "template": {"type": ["string", "null"]},
        },
        "required": ["name", "format", "content", "template"],
    },
    "computer_use": {
        "properties": {
            "task": {"type": "string"}, "max_steps": {"type": ["integer", "null"]},
        },
        "required": ["task", "max_steps"],
    },
}


def tool_schemas(context: ToolContext) -> list[dict]:
    """Expose only authorized tools as strict function definitions."""
    definitions = []
    for name, description in available_tools(context).items():
        parameters = _TOOL_PARAMETERS[name]
        definitions.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": parameters["properties"],
                    "required": parameters["required"],
                    "additionalProperties": False,
                },
            },
        })
    return definitions


def validate_tool_arguments(name: str, arguments: dict) -> dict:
    if name not in _TOOL_PARAMETERS:
        raise ValueError(f"未知工具：{name}")
    if not isinstance(arguments, dict):
        raise ValueError("工具參數必須是 JSON 物件")
    allowed = set(_TOOL_PARAMETERS[name]["properties"])
    unknown = set(arguments) - allowed
    if unknown:
        raise ValueError(f"工具 {name} 包含未定義參數：{', '.join(sorted(unknown))}")
    for key, spec in _TOOL_PARAMETERS[name]["properties"].items():
        if key not in arguments:
            continue  # local-model compatibility for nullable fields
        value = arguments[key]
        expected = spec.get("type")
        accepted = expected if isinstance(expected, list) else [expected]
        if value is None and "null" in accepted:
            continue
        valid = (
            ("string" in accepted and isinstance(value, str))
            or ("integer" in accepted and isinstance(value, int) and not isinstance(value, bool))
            or ("array" in accepted and isinstance(value, list))
        )
        if not valid:
            raise ValueError(f"工具 {name} 的 {key} 型別不正確")
    return arguments


def redact_tool_arguments(name: str, arguments: dict) -> dict:
    """Keep an audit trace without persisting generated source or document bodies."""
    redacted = dict(arguments)
    protected_keys = {"code", "command", "content"}
    if name == "computer_use":
        protected_keys.add("task")
    for key in protected_keys:
        value = redacted.get(key)
        if isinstance(value, str):
            redacted[key] = {
                "redacted": True,
                "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
                "characters": len(value),
            }
    return redacted


def audit_tool_result(name: str, result: object) -> dict:
    """Create a durable audit without retaining file contents or command output."""
    text = str(result)
    audit: dict[str, object] = {
        "redacted": True,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "characters": len(text),
    }
    if name in {"run_python", "run_powershell"}:
        try:
            execution = json.loads(text)
        except (TypeError, ValueError):
            execution = None
        if isinstance(execution, dict):
            audit["exit_code"] = execution.get("exit_code")
            audit["cancel_supported"] = bool(execution.get("cancel_supported"))
            audit["execution_mode"] = execution.get("execution_mode")
            for stream_name in ("stdout", "stderr"):
                stream = str(execution.get(stream_name) or "")
                audit[f"{stream_name}_characters"] = len(stream)
                audit[f"{stream_name}_sha256"] = hashlib.sha256(
                    stream.encode("utf-8")
                ).hexdigest()
    return audit


def approval_preview(name: str, arguments: dict) -> dict:
    """Return the exact operation for one-time user review.

    This preview is kept only in the live job object.  Durable traces continue
    to use :func:`redact_tool_arguments`, so generated source and document
    bodies do not become a second persistent copy.
    """
    preview: dict[str, object] = {
        "tool": name,
        "cwd": arguments.get("cwd"),
        "timeout": arguments.get("timeout"),
    }
    if name == "run_python":
        preview.update({
            "language": "python",
            "content": str(arguments.get("code") or ""),
            "security_boundary": "process isolation only; not an operating-system sandbox",
        })
    elif name == "run_powershell":
        preview.update({
            "language": "powershell",
            "content": str(arguments.get("command") or ""),
            "security_boundary": "runs with the current operating-system user permissions",
        })
    elif name == "computer_use":
        preview.update({
            "language": "text",
            "content": str(arguments.get("task") or ""),
            "data_egress": "screen captures are sent to the configured model service",
        })
    elif name == "web_search":
        preview.update({
            "language": "json",
            "content": json.dumps(arguments, ensure_ascii=False, indent=2),
            "data_egress": "queries are sent to external search and page providers after a local file was read",
        })
    elif name == "write_text_file":
        preview.update({
            "language": "text",
            "path": arguments.get("path"),
            "content": str(arguments.get("content") or ""),
        })
    else:
        preview.update({"language": "json", "content": json.dumps(arguments, ensure_ascii=False, indent=2)})
    return preview


def parse_tool_call(text: str) -> dict | None:
    calls = parse_tool_calls(text)
    return calls[0] if calls else None


def parse_tool_calls(text: str) -> list[dict]:
    multi = re.search(r"<<<TOOL_CALLS>>>\s*(.*?)\s*<<<END_TOOL_CALLS>>>", text, re.DOTALL)
    if multi:
        parsed = json.loads(multi.group(1))
        if not isinstance(parsed, list) or not parsed:
            raise ValueError("工具呼叫清單必須是非空 JSON 陣列")
        calls = parsed
    else:
        match = re.search(r"<<<TOOL_CALL>>>\s*(.*?)\s*<<<END_TOOL_CALL>>>", text, re.DOTALL)
        if not match:
            return []
        calls = [json.loads(match.group(1))]
    normalized = []
    for parsed in calls[:8]:
        if not isinstance(parsed, dict) or not parsed.get("name") or not isinstance(parsed.get("arguments", {}), dict):
            raise ValueError("工具呼叫格式不正確")
        normalized.append({"name": str(parsed["name"]), "arguments": parsed.get("arguments", {})})
    return normalized


def can_run_in_parallel(call: dict, workspace: Path) -> bool:
    if call.get("name") not in {"list_files", "read_file"}:
        return False
    requested = Path(str(call.get("arguments", {}).get("path", "."))).expanduser()
    return not requested.is_absolute() and ".." not in requested.parts


def _resolve(context: ToolContext, value: str, must_exist: bool = False) -> Path:
    requested = Path(str(value or ".")).expanduser()
    if requested.is_absolute():
        if not context.full_access:
            raise PermissionError("完整路徑需要啟用完整存取")
        target = requested.resolve()
    else:
        target = resolve_inside(context.workspace, str(requested))
    if must_exist and not target.exists():
        raise FileNotFoundError(str(target))
    return target


def _knowledge_search(context: ToolContext, query: str, top_k: int) -> str:
    index = shared_knowledge_index(context.kb_dir.parent / ".bdbu_data" / "knowledge.sqlite3")
    index.refresh(context.kb_dir, cancelled=context.cancelled)
    selected = index.search_many(
        [query], top_k=max(1, min(30, top_k)), max_chars=70000,
        min_score=0.02, per_source_limit=max(3, min(8, int(top_k) // 2)),
        retrieval_mode=context.knowledge_retrieval_mode,
        cancelled=context.cancelled,
    )
    return "\n\n".join(f"來源：{item['source']}\n{item['text']}" for item in selected) or "知識庫沒有符合內容"


def _format_label(value: str, name: str) -> str:
    normalized = str(value or "").lower().strip().lstrip(".")
    if normalized in EXTENSION_TO_FORMAT:
        return EXTENSION_TO_FORMAT[normalized]
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix in EXTENSION_TO_FORMAT:
        return EXTENSION_TO_FORMAT[suffix]
    for label in FORMAT_INFO:
        if value == label:
            return label
    raise ValueError(f"不支援的文件格式：{value or suffix}")


def execute_tool(context: ToolContext, name: str, arguments: dict) -> str:
    tools = available_tools(context)
    if name not in tools:
        raise PermissionError(f"工具未啟用或權限不足：{name}")
    if context.cancelled():
        raise ChatJobCancelled()
    arguments = validate_tool_arguments(name, arguments)
    trace_arguments = redact_tool_arguments(name, arguments)
    emit_progress(context.report, f"執行工具：{name}", 35, f"參數：{json.dumps(trace_arguments, ensure_ascii=False)[:500]}")

    approval_needed = name in {"run_python", "run_powershell", "computer_use"}
    if (
        name == "web_search"
        and context.local_data_read
        and os.getenv("BDBU_APPROVE_WEB_AFTER_LOCAL_READ", "true").strip().casefold()
        not in {"0", "false", "no", "off"}
    ):
        approval_needed = True
    requested_path = str(arguments.get("path") or arguments.get("cwd") or ".")
    path_tools = {
        "list_files", "read_file", "write_text_file", "run_python", "run_powershell"
    }
    bound_target: Path | None = None
    if name in path_tools:
        bound_target = _resolve(
            context,
            requested_path,
            must_exist=name in {"list_files", "read_file", "run_python", "run_powershell"},
        )
    if name in {"list_files", "read_file", "write_text_file"}:
        assert bound_target is not None
        approval_needed = not bound_target.is_relative_to(context.workspace.resolve())
    if approval_needed:
        preview = approval_preview(name, arguments)
        if bound_target is not None:
            preview["canonical_target"] = str(bound_target)
            preview["path"] = str(bound_target)
        request = {
            "action": name,
            "summary": (
                "Agent 已讀取本機資料，現在要求對外執行網路搜尋"
                if name == "web_search" and context.local_data_read
                else f"Agent 要求執行 {name}"
            ),
            "arguments": trace_arguments,
            "canonical_target": str(bound_target) if bound_target is not None else None,
            "preview": preview,
        }
        if context.request_approval is None:
            raise ToolApprovalRequired(request)
        if not context.request_approval(request):
            raise PermissionError(f"使用者已拒絕操作：{name}")
        # Approval and task cancellation can race.  Re-check at the authority
        # boundary before spawning a process, writing externally, or issuing a
        # desktop action; a late approval must never resurrect a stopped job.
        if context.cancelled():
            raise ChatJobCancelled()
        if bound_target is not None:
            rebound = _resolve(
                context,
                requested_path,
                must_exist=name in {"list_files", "read_file", "run_python", "run_powershell"},
            )
            canonical_key = os.path.normcase(os.path.abspath(str(bound_target)))
            rebound_key = os.path.normcase(os.path.abspath(str(rebound)))
            if canonical_key != rebound_key:
                raise PermissionError(
                    "核准後目標路徑已改變；已拒絕執行，請重新發起核准"
                )

    if name == "knowledge_search":
        result = _knowledge_search(context, str(arguments.get("query") or context.task), int(arguments.get("top_k") or 12))
    elif name == "web_search":
        raw_queries = arguments.get("queries")
        if isinstance(raw_queries, list):
            queries = [str(item) for item in raw_queries[:8]]
        else:
            queries = [str(arguments.get("query") or context.task)]
        previous_urls = {item.get("url") for item in context.sources}
        context.sources, research_plan = research_web(
            queries,
            context.sources,
            mode=context.web_mode,
            cancelled=context.cancelled,
            report=context.report,
        )
        if context.source_registrar:
            context.sources = context.source_registrar(context.sources)
        context.research_plans.append(research_plan)
        current_sources = [item for item in context.sources if item.get("url") not in previous_urls]
        result = json.dumps(research_plan, ensure_ascii=False) + "\n\n" + (
            sources_as_context(current_sources or context.sources) or "沒有找到公開網頁來源"
        )
    elif name == "list_files":
        root = bound_target
        assert root is not None
        if not root.is_dir():
            raise ValueError("指定路徑不是資料夾")
        result = json.dumps(list_workspace(root, max_files=500), ensure_ascii=False)
    elif name == "read_file":
        path = bound_target
        assert path is not None
        result = extract_text(path)
        context.local_data_read = True
    elif name == "write_text_file":
        content = str(arguments.get("content", ""))
        target = bound_target
        assert target is not None
        relative = (
            target.relative_to(context.workspace.resolve())
            if target.is_relative_to(context.workspace.resolve()) else None
        )
        saved = save_text_path(
            target,
            content,
            versioned=bool(
                relative is not None
                and relative.parts
                and relative.parts[0].casefold() == "outputs"
            ),
        )
        result = f"已儲存：{saved}"
    elif name == "run_python":
        cwd = bound_target
        assert cwd is not None
        execution = run_python(
            cwd,
            str(arguments.get("code", "")),
            timeout=max(1, min(300, int(arguments.get("timeout") or 60))),
            register_cancel_handler=context.register_cancel_handler,
        )
        result = json.dumps(execution, ensure_ascii=False)
    elif name == "run_powershell":
        cwd = bound_target
        assert cwd is not None
        execution = run_powershell(
            cwd,
            str(arguments.get("command", "")),
            timeout=max(1, min(300, int(arguments.get("timeout") or 60))),
            register_cancel_handler=context.register_cancel_handler,
        )
        result = json.dumps(execution, ensure_ascii=False)
    elif name == "create_file":
        requested_name = Path(str(arguments.get("name") or "knowledge_output")).name
        label = _format_label(str(arguments.get("format") or ""), requested_name)
        service = ArtifactService(
            workspace=context.workspace,
            docx_templates=context.docx_templates,
            report=context.report,
            cancelled=context.cancelled,
        )
        artifact = service.create(ArtifactRequest(
            name=requested_name,
            format_label=label,
            content=str(arguments.get("content") or ""),
            template=str(arguments.get("template") or ""),
        ))
        context.artifacts.append(artifact)
        result = json.dumps({
            "saved_to": artifact.get("saved_to"),
            "name": artifact["name"],
            "format": label,
            "qa": artifact.get("qa"),
        }, ensure_ascii=False)
    else:
        computer_result = run_computer_task(
            client=context.client,
            model=context.model,
            reasoning_level=context.reasoning_level,
            task=str(arguments.get("task") or context.task),
            # One approved invocation may perform at most one desktop action.
            # Further actions require a new tool call and a fresh approval.
            max_steps=1,
            report=context.report,
            cancelled=context.cancelled,
            register_cancel_handler=context.register_cancel_handler,
        )
        context.computer_result = computer_result
        result = json.dumps(computer_result, ensure_ascii=False)

    clipped = str(result)[:80000]
    context.trace.append({
        "tool": name,
        "arguments": trace_arguments,
        "result": json.dumps(audit_tool_result(name, result), ensure_ascii=False),
    })
    return clipped
