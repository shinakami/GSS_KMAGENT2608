"""Opt-in MCP stdio adapter. All launches go through the caller's approval gate.

Uses the maintained MCP SDK v1 API, with an explicit <2 dependency boundary.
No arbitrary model-provided commands, auto-installation, HTTP or automatic retries.
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator

from .chat_jobs import ChatJobCancelled


def load_mcp_servers() -> dict:
    path = os.getenv("BDBU_MCP_CONFIG", "").strip()
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    servers = data.get("servers")
    if not isinstance(servers, dict):
        raise ValueError("MCP 設定需要 servers 物件")
    enabled = {}
    for name, config in servers.items():
        if not isinstance(config, dict):
            raise ValueError("MCP 伺服器設定必須為物件")
        if config.get("enabled") is not True:
            continue
        _validate_config(config)
        enabled[name] = deepcopy(config)
    return enabled


def _validate_config(config: dict) -> None:
    if set(config) - {"enabled", "transport", "command", "args", "allowed_tools", "timeout"}:
        raise ValueError("MCP 設定含未知欄位；不接受 env、shell 或動態命令")
    if config.get("transport") != "stdio":
        raise ValueError("本版 MCP 僅支援明確核准的 stdio 伺服器")
    command = config.get("command")
    if not isinstance(command, str) or not Path(command).is_absolute() or not Path(command).is_file():
        raise ValueError("MCP command 必須是已安裝執行檔的完整路徑")
    for key in ("args", "allowed_tools"):
        if not isinstance(config.get(key), list) or not all(isinstance(item, str) for item in config[key]):
            raise ValueError(f"MCP {key} 必須為字串清單")
    if not config["allowed_tools"]:
        raise ValueError("MCP 必須設定非空的 allowed_tools 白名單")
    timeout = config.get("timeout", 60)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 1 <= timeout <= 300:
        raise ValueError("MCP timeout 必須介於 1–300 秒")


def bind_server(servers: dict, arguments: dict) -> dict:
    name = arguments["server"]
    if name not in servers:
        raise PermissionError("MCP 伺服器未啟用")
    config = deepcopy(servers[name])
    _validate_config(config)
    if config.get("enabled") is not True:
        raise PermissionError("MCP 伺服器已停用")
    if arguments["action"] == "call" and arguments.get("tool") not in config["allowed_tools"]:
        raise PermissionError("MCP 工具不在管理者白名單")
    # Immutable per-call snapshot is also shown in the approval preview.
    return config


async def _exchange(config: dict, request: dict) -> str:
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as exc:
        raise RuntimeError("MCP 尚未安裝；請安裝 requirements-mcp.txt 後再啟用") from exc
    # Never inherit model credentials or arbitrary server-configured environment.
    keys = {"SYSTEMROOT", "WINDIR", "PATH", "PATHEXT", "TEMP", "TMP", "LANG"}
    environment = {k: v for k, v in os.environ.items() if k.upper() in keys}
    parameters = StdioServerParameters(command=config["command"], args=config["args"], env=environment)
    # Keep SDK diagnostics off application logs (servers may print credentials).
    with open(os.devnull, "w") as errlog:
        async with stdio_client(parameters, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                found = {}
                cursor = None
                seen = set()
                for _ in range(20):
                    page = await session.list_tools(cursor=cursor)
                    for tool in page.tools:
                        if tool.name in config["allowed_tools"]:
                            found[tool.name] = tool
                    cursor = page.nextCursor
                    if not cursor:
                        break
                    if cursor in seen:
                        raise ValueError("MCP 工具分頁重複")
                    seen.add(cursor)
                else:
                    raise ValueError("MCP 工具分頁超出安全預算")
                if request["action"] == "list":
                    return json.dumps({"tools": [
                        {"name": tool.name, "description": tool.description, "inputSchema": tool.inputSchema}
                        for tool in found.values()
                    ]}, ensure_ascii=False)
                tool = found.get(request["tool"])
                if tool is None:
                    raise ValueError("MCP 伺服器未提供指定工具")
                schema = tool.inputSchema
                # Do not allow schemas to fetch remote references during validation.
                def check_refs(value):
                    if isinstance(value, dict):
                        for key, item in value.items():
                            if key in {"$ref", "$dynamicRef"} and isinstance(item, str) and not item.startswith("#"):
                                raise ValueError("MCP Schema 不可引用外部資源")
                            check_refs(item)
                    elif isinstance(value, list):
                        for item in value:
                            check_refs(item)
                check_refs(schema)
                Draft202012Validator.check_schema(schema)
                args = json.loads(request.get("arguments_json") or "{}")
                if not isinstance(args, dict) or not Draft202012Validator(schema).is_valid(args):
                    raise ValueError("MCP 參數不符合遠端 inputSchema")
                result = await session.call_tool(tool.name, args)
                if result.isError:
                    raise RuntimeError("MCP 工具回報失敗；未自動重試，請檢查外部系統的實際狀態")
                return json.dumps(result.model_dump(mode="json", exclude_none=True), ensure_ascii=False)


def call_mcp(config: dict, request: dict, *, cancelled) -> str:
    async def run():
        if cancelled():
            raise ChatJobCancelled()
        # Entire connection lifecycle (including handshake and discovery) is bounded.
        async def operation():
            deadline = asyncio.timeout(config.get("timeout", 60))
            try:
                async with deadline:
                    return await _exchange(config, request)
            except Exception:
                # SDK TaskGroup cleanup can replace cancellation with an
                # ExceptionGroup; retain the actual lifecycle timeout cause.
                if deadline.expired():
                    raise TimeoutError("MCP 連線或工具執行逾時") from None
                raise
        task = asyncio.create_task(operation())
        try:
            while not task.done():
                if cancelled():
                    task.cancel()
                    raise ChatJobCancelled()
                await asyncio.wait({task}, timeout=0.1)
            result = await task
            if len(result) > 200_000:
                raise ValueError("MCP 回傳內容超出安全預算；請縮小查詢，不會靜默截斷")
            return result
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    return asyncio.run(run())
