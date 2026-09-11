"""Keep formal approval separate from explicit draft access."""

from pathlib import Path


_KNOWLEDGE_FINDING_PREFIXES = (
    "knowledge_", "retrieval_", "citation_", "evidence_", "source_coverage_",
)


def categorize_artifact_findings(artifact: dict) -> dict[str, list[dict]]:
    """Keep evidence-quality findings separate from binary document defects."""
    audit = artifact.get("template_audit") or artifact
    groups: dict[str, list[dict]] = {"knowledge": [], "document": []}
    seen: set[tuple[str, str, str]] = set()
    candidates = list(audit.get("warnings") or [])
    qa = audit.get("qa_levels") or artifact.get("qa_levels") or {}
    for level in ("blocking", "recoverable", "warnings"):
        candidates.extend(qa.get(level) or [])
    for raw in candidates:
        finding = raw if isinstance(raw, dict) else {
            "code": "document_warning", "severity": "warning", "message": str(raw)
        }
        code = str(finding.get("code") or "document_warning")
        severity = str(finding.get("severity") or "warning")
        message = str(finding.get("message") or code)
        identity = (code, severity, message)
        if identity in seen:
            continue
        seen.add(identity)
        category = (
            "knowledge"
            if code.casefold().startswith(_KNOWLEDGE_FINDING_PREFIXES)
            else "document"
        )
        groups[category].append(dict(finding))
    return groups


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
