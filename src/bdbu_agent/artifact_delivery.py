"""Keep formal approval separate from explicit draft access."""

from pathlib import Path
import re


def requested_deliverables(prompt: str) -> list[dict]:
    """Conservative explicit output count/format extraction; never infer input filenames."""
    from .artifact_builder import infer_formats, wants_artifact
    if not wants_artifact(prompt):
        return []
    formats = infer_formats(prompt)
    count = len(formats)
    match = re.search(r"(?:輸出|產生|產出|生成|交付|製作)\s*([1-9]\d?|[一二兩三四五六七八九十])\s*[份個張]", prompt)
    if match and len(formats) == 1:
        value = match.group(1)
        count = int(value) if value.isdigit() else {"一": 1, "二": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}[value]
    return [{"name": "", "format": formats[min(i, len(formats) - 1)]} for i in range(count)] if formats else []


def delivery_item(artifact: dict | None, *, requested_name: str = "", requested_format: str = "") -> dict:
    """One truthful delivery record shared by tools, UI pipelines and verification."""
    from .artifact_builder import FORMAT_INFO, EXTENSION_TO_FORMAT
    artifact = artifact or {}
    audit = artifact.get("template_audit") or artifact
    levels = audit.get("qa_levels") or artifact.get("qa_levels") or {}
    gate = audit.get("quality_gate") or artifact.get("quality_gate") or {}
    actual_name = str(artifact.get("name") or "")
    actual_ext = Path(actual_name).suffix.lstrip(".").lower()
    expected_ext = FORMAT_INFO.get(requested_format, (requested_format.lstrip("."), ""))[0]
    if not expected_ext:
        expected_ext = Path(requested_name).suffix.lstrip(".").lower()
    candidate = bool(audit.get("candidate_only") or artifact.get("candidate_only")
                     or levels.get("status") == "blocked"
                     or levels.get("candidate_downloadable") is False
                     or gate.get("status") == "failed"
                     or (expected_ext and expected_ext.lower() != actual_ext))
    return {
        "requested_name": requested_name, "requested_format": requested_format,
        "actual_name": actual_name, "actual_format": EXTENSION_TO_FORMAT.get(actual_ext, actual_ext),
        "status": "failed" if not artifact else "candidate" if candidate else "delivered",
        "candidate_only": candidate, "qa_levels": levels, "quality_gate": gate,
        "blocking_findings": [str(x.get("code") or "unknown") for x in levels.get("blocking", []) if isinstance(x, dict)],
        "warnings": audit.get("warnings", artifact.get("warnings", [])),
    }


def delivery_manifest(expected: list[dict], artifacts: list[dict]) -> dict:
    remaining = list({str(a.get("saved_to") or a.get("name") or id(a)): a for a in artifacts}.values())
    items = []
    for requirement in expected:
        name = str(requirement.get("name") or "")
        match = next((a for a in remaining if name and (a.get("requested_name") == name or a.get("name") == name)), None)
        if match is None and not name:
            match = next((a for a in remaining if delivery_item(a, requested_format=requirement.get("format", ""))["status"] == "delivered"), None)
            if match is None:
                match = next((a for a in remaining if a.get("requested_format") == requirement.get("format")), None)
        if match is not None:
            remaining.remove(match)
        items.append(delivery_item(match, requested_name=name, requested_format=str(requirement.get("format") or "")))
    count = sum(x["status"] == "delivered" for x in items)
    return {"status": "pass" if items and count == len(items) else "partial",
            "expected_count": len(items), "delivered_count": count, "items": items,
            "unmatched_artifacts": [a.get("name") for a in remaining]}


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
