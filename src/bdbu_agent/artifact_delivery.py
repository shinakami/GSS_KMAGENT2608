"""Keep formal approval separate from explicit draft access."""

from pathlib import Path


def artifact_download_policy(artifact: dict) -> dict:
    audit = artifact.get("template_audit") or artifact
    qa = audit.get("qa_levels") or artifact.get("qa_levels") or {}
    binary = Path(artifact.get("name", "")).suffix.lower() in {".docx", ".pdf"}
    blocked = binary and bool(
        qa.get("status") == "blocked"
        or qa.get("candidate_downloadable") is False
        or (audit.get("quality_gate") or {}).get("status") == "failed"
    )
    # Older saved candidates set candidate_downloadable=False for formal QA.
    # Only an explicitly marked candidate with a verified package is eligible.
    candidate = bool(audit.get("candidate_only") or artifact.get("candidate_only"))
    package = (audit.get("package_validation") or {}).get("status")
    draft_allowed = bool(blocked and candidate and package in {"valid", "validated", "pass"})
    reasons = [str(item.get("message") or item.get("code") or "文件檢查未通過")
               for item in qa.get("blocking", []) if isinstance(item, dict)]
    layout = audit.get("layout_integrity") or audit.get("layout") or {}
    for key, label in (("oversized_body_paragraphs", "字級過大"),
                       ("centered_long_paragraphs", "長段落置中或靠右")):
        for item in layout.get(key, []):
            reasons.append(f"段落 {item.get('paragraph')}：{label}；{item.get('preview', '')}")
    name = str(artifact.get("name") or "document.docx")
    if draft_allowed and "候選" not in Path(name).stem:
        name = f"{Path(name).stem}_候選{Path(name).suffix}"
    return {"blocked": blocked, "draft_allowed": draft_allowed,
            "download_name": name, "reasons": reasons}
