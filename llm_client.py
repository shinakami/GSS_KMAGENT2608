from openai import BadRequestError


SPEED_INSTRUCTIONS = {
    "快速": "優先快速作答。先給直接結論，只保留必要說明，避免重複與冗長鋪陳。",
    "平衡": "在速度與完整度間取得平衡。先回答核心問題，再補充必要依據與注意事項。",
    "完整": "提供完整且結構清楚的回答。涵蓋重要細節、限制、依據與可執行步驟。",
}

REASONING_INSTRUCTIONS = {
    "低": "使用直接、低延遲的推理方式，處理明確問題時不要過度分析。",
    "中": "進行適度驗證與推理，檢查關鍵假設後再回答。",
    "高": "進行深入推理與交叉檢查，處理複雜問題時先充分規劃並驗證一致性，但不要輸出隱藏思考過程。",
}

REASONING_VALUES = {"低": "low", "中": "medium", "高": "high"}


def behavior_instruction(speed: str, reasoning: str) -> str:
    return SPEED_INSTRUCTIONS[speed] + "\n" + REASONING_INSTRUCTIONS[reasoning]


def create_completion(client, reasoning: str, **kwargs):
    """Use native reasoning controls when supported; retry compatibly otherwise."""
    try:
        return client.chat.completions.create(
            reasoning_effort=REASONING_VALUES[reasoning],
            **kwargs,
        )
    except (BadRequestError, TypeError) as exc:
        message = str(exc).lower()
        unsupported = any(term in message for term in ("reasoning_effort", "unknown", "unsupported", "unexpected"))
        if not unsupported:
            raise
        return client.chat.completions.create(**kwargs)

