from src.bdbu_agent.chat_settings import normalize_mode_settings


def test_general_and_knowledge_defaults_are_independent():
    models = ["gemma-4-31b"]
    general = normalize_mode_settings("general_chat", {}, models, models[0])
    knowledge = normalize_mode_settings("knowledge_content", {}, models, models[0])
    assert general["temperature"] == 0.7
    assert knowledge["temperature"] == 0.3
    assert general["knowledge_retrieval_mode"] == "off"
    assert knowledge["knowledge_retrieval_mode"] == "off"
    general["system_prompt"] = "changed"
    assert knowledge["system_prompt"] != "changed"


def test_invalid_persisted_values_are_normalized():
    result = normalize_mode_settings(
        "knowledge_content",
        {"model": "missing", "temperature": 9, "agent_max_rounds": 99, "top_k": 1},
        ["model-a"],
        "model-a",
    )
    assert result["model"] == "model-a"
    assert result["temperature"] == 2.0
    assert result["agent_max_rounds"] == 12
    assert result["top_k"] == 3
    assert result["document_strategy"] == "完整內容優先"


def test_blank_system_prompt_is_repaired_to_mode_default():
    result = normalize_mode_settings(
        "general_chat", {"system_prompt": "   "}, ["model-a"], "model-a"
    )
    assert result["system_prompt"].startswith("你是 BDBU")


def test_general_chat_cannot_restore_agent_or_computer_permissions():
    result = normalize_mode_settings(
        "general_chat",
        {
            "agent_tools_enabled": True,
            "computer_use_requested": True,
            "local_paths": "C:/secret",
            "knowledge_retrieval_mode": "hybrid",
        },
        ["model-a"],
        "model-a",
    )
    assert result["agent_tools_enabled"] is False
    assert result["computer_use_requested"] is False
    assert result["local_paths"] == ""
    assert result["knowledge_retrieval_mode"] == "off"


def test_invalid_knowledge_retrieval_mode_returns_to_off():
    result = normalize_mode_settings(
        "knowledge_content",
        {"knowledge_retrieval_mode": "unknown"},
        ["model-a"],
        "model-a",
    )

    assert result["knowledge_retrieval_mode"] == "off"
