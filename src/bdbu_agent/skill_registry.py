"""BDBU routing over the manifest-only loader; no evaluator material is injected."""
from .skill_loader import Skill, load_skills, skill_catalog


def select_skill(task: str, *, route: str = "", templates: bool = False) -> Skill:
    text = task.casefold()
    if route == "template_document":
        name = "template-document-conversion"
    elif route in {"knowledge_document", "document"}:
        name = "knowledge-document-production"
    elif templates and any(word in text for word in ("範本", "套版", "格式相同", "轉成", "轉換")):
        name = "template-document-conversion"
    elif any(word in text for word in ("產製", "輸出", "生成", "製作", "匯出", "整理成", "總結成")) and any(
        word in text for word in ("文件", "pdf", "word", "docx", "excel", "xlsx", "ppt", "報告")
    ):
        name = "knowledge-document-production"
    elif any(word in text for word in ("python", "powershell", "執行程式", "腳本", "debug")):
        name = "code-task-review"
    elif any(word in text for word in ("搜尋", "研究", "查詢", "最新", "比較", "調查")):
        name = "evidence-research"
    else:
        name = "task-planning"
    return load_skills([name]).skills[0]
