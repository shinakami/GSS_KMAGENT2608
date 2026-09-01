"""Independent, persistent settings for general chat and knowledge production."""

from __future__ import annotations


MODE_DEFAULTS = {
    "general_chat": {
        "model": "自動（任務路由）",
        "routing_policy_version": 2,
        "system_prompt": "你是 BDBU 的專業、親切且可靠的 AI 助理。請使用繁體中文回答。",
        "temperature": 0.7,
        "response_speed": "平衡",
        "research_mode": "自動判斷",
        "reasoning_level": "中",
        "web_enabled": False,
        "agent_tools_enabled": False,
        "agent_max_rounds": 6,
        "computer_use_requested": False,
        "computer_use_max_steps": 8,
        "top_k": 12,
        "knowledge_retrieval_mode": "off",
        "knowledge_rerank_enabled": False,
        "document_strategy": "完整內容優先",
        "local_paths": "",
    },
    "knowledge_content": {
        "model": "自動（任務路由）",
        "routing_policy_version": 2,
        "system_prompt": "你是專業的知識庫內容助理。必須優先依據提供的知識庫與附件回答；不可捏造來源中沒有的事實。若資料不足，請明確說明。使用繁體中文，並依使用者指定的格式產出。",
        "temperature": 0.3,
        "response_speed": "平衡",
        "research_mode": "自動判斷",
        "reasoning_level": "中",
        "web_enabled": False,
        "agent_tools_enabled": True,
        "agent_max_rounds": 6,
        "computer_use_requested": False,
        "computer_use_max_steps": 8,
        "top_k": 12,
        "knowledge_retrieval_mode": "off",
        "knowledge_rerank_enabled": False,
        "document_strategy": "完整內容優先",
        "local_paths": "",
    },
}


def normalize_mode_settings(scope: str, value: object, available_models: list[str], default_model: str) -> dict:
    if scope not in MODE_DEFAULTS:
        raise ValueError(f"未知的聊天設定範圍：{scope}")
    settings = dict(MODE_DEFAULTS[scope])
    incoming_version = 0
    if isinstance(value, dict):
        try:
            incoming_version = int(value.get("routing_policy_version") or 0)
        except (TypeError, ValueError):
            incoming_version = 0
        for key in settings:
            if key in value:
                settings[key] = value[key]
        # Version 2 activates benchmark-backed automatic routing for existing
        # mode settings once. Subsequent explicit user selections are kept.
        if incoming_version >= 2 and isinstance(value.get("model"), str):
            settings["model"] = value["model"]
    selected_model = settings.get("model", default_model)
    settings["model"] = selected_model if selected_model in available_models else default_model
    if scope == "general_chat":
        # This is a hard product boundary, not a remembered UI preference.
        settings["agent_tools_enabled"] = False
        settings["computer_use_requested"] = False
        settings["local_paths"] = ""
        settings["knowledge_retrieval_mode"] = "off"
    if not isinstance(settings.get("system_prompt"), str) or not settings["system_prompt"].strip():
        settings["system_prompt"] = MODE_DEFAULTS[scope]["system_prompt"]
    settings["temperature"] = max(0.0, min(2.0, float(settings["temperature"])))
    settings["agent_max_rounds"] = max(1, min(12, int(settings["agent_max_rounds"])))
    settings["computer_use_max_steps"] = max(1, min(30, int(settings["computer_use_max_steps"])))
    settings["top_k"] = max(3, min(30, int(settings["top_k"])))
    if settings.get("knowledge_retrieval_mode") not in {"off", "shadow", "hybrid"}:
        settings["knowledge_retrieval_mode"] = "off"
    settings["knowledge_rerank_enabled"] = bool(settings.get("knowledge_rerank_enabled", False))
    if settings["document_strategy"] not in {"完整內容優先", "版面優先", "摘要優先", "嚴格版面"}:
        settings["document_strategy"] = "完整內容優先"
    if settings["response_speed"] not in {"快速", "平衡", "完整"}:
        settings["response_speed"] = "平衡"
    if settings.get("research_mode") not in {"自動判斷", "快速查詢", "深度研究"}:
        settings["research_mode"] = "自動判斷"
    if settings["reasoning_level"] not in {"低", "中", "高"}:
        settings["reasoning_level"] = "中"
    return settings
