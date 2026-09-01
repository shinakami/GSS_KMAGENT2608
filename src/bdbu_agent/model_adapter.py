"""Provider-neutral model capabilities and Chat Completions adaptation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

from openai import BadRequestError, NotFoundError, UnprocessableEntityError

from .llm_client import create_completion


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    provider: str
    native_tool_calling: bool
    structured_outputs: bool
    image_input: bool
    reasoning_effort: bool
    responses_api: bool = False


@dataclass(slots=True)
class AgentTurn:
    content: str
    tool_calls: list[dict[str, Any]]
    assistant_message: dict[str, Any]


def capabilities_for_model(model: str, base_url: str = "") -> ModelCapabilities:
    """Combine benchmark evidence, passive live probes and safe defaults."""
    from .model_capabilities import benchmark_capabilities, observed_capabilities

    name = str(model).casefold()
    local = bool(base_url and "api.openai.com" not in base_url.casefold())
    benchmark = benchmark_capabilities(model, base_url)
    observed = observed_capabilities(base_url, model)
    tool_override = os.getenv("LOCAL_LLM_NATIVE_TOOLS", "auto").strip().casefold()
    if tool_override in {"1", "true", "yes", "on"}:
        native_tools = True
    elif tool_override in {"0", "false", "no", "off"}:
        native_tools = False
    else:
        native_tools = "gpt-oss" in name or not local
    if "native_tool_calling" in observed:
        native_tools = bool(observed["native_tool_calling"].get("value"))
    image_input = "gpt-oss" not in name
    structured_outputs = bool(benchmark.get("structured_outputs", native_tools))
    if "structured_outputs" in observed:
        structured_outputs = bool(observed["structured_outputs"].get("value"))
    reasoning_effort = bool(benchmark.get("reasoning_effort", True))
    if "reasoning_effort" in observed:
        reasoning_effort = bool(observed["reasoning_effort"].get("value"))
    return ModelCapabilities(
        provider="openai" if not local else "gss",
        native_tool_calling=native_tools,
        structured_outputs=structured_outputs,
        image_input=image_input,
        reasoning_effort=reasoning_effort,
        responses_api=not local,
    )


def _serialized_tool_call(call: Any) -> dict[str, Any]:
    function = call.function
    return {
        "id": str(call.id),
        "type": "function",
        "function": {"name": str(function.name), "arguments": str(function.arguments or "{}")},
    }


def create_native_agent_turn(
    client,
    reasoning_level: str,
    *,
    model: str,
    fallback_models: list[str] | None = None,
    messages: list[dict],
    tools: list[dict],
    temperature: float,
    cancelled=None,
    register_cancel_handler=None,
    context_update=None,
) -> AgentTurn:
    """Make one schema-constrained native tool turn using Chat Completions."""
    if register_cancel_handler is not None:
        stream = create_completion(
            client,
            reasoning_level,
            cancelled=cancelled,
            model=model,
            fallback_models=fallback_models or [],
            context_update=context_update,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            temperature=temperature,
            stream=True,
        )
        close_stream = getattr(stream, "close", lambda: None)
        register_cancel_handler(close_stream)
        content_parts: list[str] = []
        pending_calls: dict[int, dict[str, str]] = {}
        try:
            for event in stream:
                if cancelled and cancelled():
                    raise InterruptedError("native tool response cancelled")
                delta = event.choices[0].delta
                if getattr(delta, "content", None):
                    content_parts.append(str(delta.content))
                for call in list(getattr(delta, "tool_calls", None) or []):
                    index = int(getattr(call, "index", 0) or 0)
                    current = pending_calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
                    if getattr(call, "id", None):
                        current["id"] = str(call.id)
                    function = getattr(call, "function", None)
                    if function is not None:
                        if getattr(function, "name", None):
                            current["name"] += str(function.name)
                        if getattr(function, "arguments", None):
                            current["arguments"] += str(function.arguments)
        finally:
            close_stream()
        content = "".join(content_parts)
        calls = []
        serialized = []
        for index in sorted(pending_calls):
            pending = pending_calls[index]
            arguments = json.loads(pending["arguments"] or "{}")
            if not isinstance(arguments, dict):
                raise ValueError(f"工具 {pending['name']} 的參數必須是 JSON 物件")
            call_id = pending["id"] or f"call_{index}"
            calls.append({"id": call_id, "name": pending["name"], "arguments": arguments})
            serialized.append({
                "id": call_id,
                "type": "function",
                "function": {"name": pending["name"], "arguments": pending["arguments"] or "{}"},
            })
        assistant_message: dict[str, Any] = {"role": "assistant", "content": content or None}
        if serialized:
            assistant_message["tool_calls"] = serialized
        return AgentTurn(content=content, tool_calls=calls, assistant_message=assistant_message)

    response = create_completion(
        client,
        reasoning_level,
        cancelled=cancelled,
        model=model,
        fallback_models=fallback_models or [],
        context_update=context_update,
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=temperature,
        stream=False,
    )
    message = response.choices[0].message
    calls = []
    serialized = []
    for call in list(getattr(message, "tool_calls", None) or []):
        raw_arguments = str(call.function.arguments or "{}")
        arguments = json.loads(raw_arguments)
        if not isinstance(arguments, dict):
            raise ValueError(f"工具 {call.function.name} 的參數必須是 JSON 物件")
        calls.append({"id": str(call.id), "name": str(call.function.name), "arguments": arguments})
        serialized.append(_serialized_tool_call(call))
    content = str(getattr(message, "content", None) or "")
    assistant_message: dict[str, Any] = {"role": "assistant", "content": content or None}
    if serialized:
        assistant_message["tool_calls"] = serialized
    return AgentTurn(content=content, tool_calls=calls, assistant_message=assistant_message)


def native_tools_unsupported(exc: Exception) -> bool:
    if isinstance(exc, (BadRequestError, NotFoundError, UnprocessableEntityError, TypeError, AttributeError)):
        if isinstance(exc, (BadRequestError, NotFoundError, UnprocessableEntityError)):
            return True
        message = str(exc).casefold()
        return any(word in message for word in (
            "tool", "function", "unsupported", "unknown", "unexpected", "not implemented",
        )) or isinstance(exc, (TypeError, AttributeError))
    return False
