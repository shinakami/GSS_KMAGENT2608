"""Fast pre-model routing for BDBU chat, research and document tasks."""

from __future__ import annotations

from pathlib import Path


DOCUMENT_WORDS = {
    "word", "docx", "excel", "xlsx", "powerpoint", "ppt", "pptx", "pdf",
    "文件", "檔案", "簡報", "試算表", "報告",
}
DOCUMENT_ACTION_WORDS = {
    "輸出", "產出", "產製", "生成", "產生", "製作", "建立", "匯出", "做成", "做一份",
    "整理成", "總結成", "彙整成", "合併成", "另存為", "撰寫一份",
}
TEMPLATE_WORDS = {
    "範本", "模板", "套版", "格式相同", "排版相同", "維持格式", "保留格式", "原格式",
    "字體", "字形", "字型", "字體大小", "排版", "格式", "版面", "樣式相同", "與附件相同", "名稱相同",
}
WEB_WORDS = {
    "搜尋網路", "網路搜尋", "上網", "網路資料", "公開資料", "最新", "目前", "今日", "即時",
    "新聞", "近期", "網頁", "網址", "外部來源", "市場行情", "法規現況",
}
CODE_WORDS = {"python", "powershell", "程式", "執行程式", "跑程式", "除錯", "debug", "測試程式"}
DEEP_RESEARCH_WORDS = {
    "深入研究", "深度研究", "全面研究", "完整研究", "詳細分析", "趨勢分析", "市場分析",
    "競品分析", "多來源比較", "交叉驗證", "研究報告", "文獻回顧", "系統性整理",
}


def _contains_any(text: str, words: set[str]) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in words)


def route_task(
    prompt: str,
    *,
    is_chat: bool,
    web_requested: bool,
    attachment_names: list[str] | None = None,
    knowledge_available: bool = False,
    response_speed: str = "平衡",
    research_mode: str = "自動判斷",
    reasoning_level: str = "中",
) -> dict:
    """Choose the lightest pipeline that still satisfies the user's request."""
    attachment_names = attachment_names or []
    suffixes = {Path(name).suffix.lower() for name in attachment_names}
    has_office_template = bool(suffixes & {".docx", ".pptx", ".xlsx", ".pdf"})
    output_requested = _contains_any(prompt, DOCUMENT_ACTION_WORDS)
    is_template_task = (
        has_office_template and output_requested and _contains_any(prompt, TEMPLATE_WORDS)
    )
    # An Office/PDF attachment is input evidence by default.  Treating its mere
    # presence as an output request made ordinary requests such as "summarize
    # this PDF" enter the expensive document pipeline and create unwanted files.
    is_document = is_template_task or (
        output_requested and _contains_any(prompt, DOCUMENT_WORDS)
    )
    explicitly_needs_web = _contains_any(prompt, WEB_WORDS)
    explicit_deep_research = _contains_any(prompt, DEEP_RESEARCH_WORDS)
    if research_mode not in {"自動判斷", "快速查詢", "深度研究"}:
        research_mode = "自動判斷"
    configured_deep_research = bool(web_requested and research_mode == "深度研究")
    deep_research = explicit_deep_research or configured_deep_research
    if research_mode == "快速查詢":
        deep_research = False
    is_code = _contains_any(prompt, CODE_WORDS)
    reasons = []

    if is_template_task:
        task_type = "template_document"
        label = "高保真範本文件"
        use_web = bool(web_requested and explicitly_needs_web)
        web_mode = "deep" if deep_research else "quick"
        use_agent_loop = False
        recommended_rounds = 1
        reasons.append("偵測到 Office/PDF 附件以及格式、字體或排版保持需求")
        reasons.append("直接使用高保真文件管線，略過不必要的多輪 Agent")
        if web_requested and not explicitly_needs_web:
            reasons.append("任務沒有要求外部或即時資料，因此自動略過網路研究")
    elif is_document and knowledge_available and not is_chat:
        task_type = "knowledge_document"
        label = "知識庫文件產製"
        use_web = web_requested
        web_mode = "deep" if deep_research else "quick"
        # The deterministic per-section document pipeline performs its own
        # knowledge retrieval and can still run deep web research beforehand.
        # Sending the same task through the general Agent loop bypasses the
        # template/DocumentIR quality contract and reintroduces file loss.
        use_agent_loop = False
        recommended_rounds = 1
        reasons.append("任務需要根據知識庫建立文件")
        reasons.append("使用逐章檢索、檢查點與四階段文件 QA，略過通用 Agent 文件寫入")
    elif web_requested:
        task_type = "deep_research" if deep_research else "quick_web_lookup"
        label = "深度網路研究" if deep_research else "快速網路查詢"
        use_web = True
        web_mode = "deep" if deep_research else "quick"
        use_agent_loop = deep_research
        recommended_rounds = 6 if deep_research else 1
        reasons.append("使用者已啟用網路搜尋")
        reasons.append(
            "優先讀取最相關來源全文，只有通過證據門檻者進入永久引用表"
            if not deep_research else "使用多查詢與較完整的來源全文研究"
        )
        if explicitly_needs_web:
            reasons.append("任務內容包含即時、最新或外部來源需求")
        if configured_deep_research and not explicit_deep_research:
            reasons.append("研究模式指定為深度研究，因此使用多查詢與完整研究契約")
        elif research_mode == "快速查詢":
            reasons.append("研究模式指定為快速查詢，回答長度不會自動放大檢索流程")
    elif is_code:
        task_type = "code_task"
        label = "程式任務"
        use_web = False
        web_mode = "off"
        use_agent_loop = True
        recommended_rounds = 4
        reasons.append("偵測到程式撰寫、執行或除錯需求")
    elif not is_chat and knowledge_available:
        task_type = "knowledge_answer"
        label = "知識庫問答"
        use_web = False
        web_mode = "off"
        use_agent_loop = False
        recommended_rounds = 1
        reasons.append("只需查詢本機知識庫，不需要外部資料")
        reasons.append("知識片段已在前置階段擷取，略過重複的 Agent 知識庫工具呼叫")
    else:
        task_type = "conversation"
        label = "一般對話"
        use_web = False
        web_mode = "off"
        use_agent_loop = False
        recommended_rounds = 1
        reasons.append("沒有偵測到工具、文件或即時資料需求")

    return {
        "task_type": task_type,
        "label": label,
        "use_web": use_web,
        "web_mode": web_mode,
        "use_agent_loop": use_agent_loop,
        "recommended_rounds": recommended_rounds,
        "citation_validation": use_web,
        "response_speed": response_speed,
        "research_mode": research_mode,
        "reasoning_level": reasoning_level,
        "depth_contract": bool(use_web and deep_research),
        "reasons": reasons,
    }
