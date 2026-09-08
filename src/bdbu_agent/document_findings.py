"""Non-destructive diagnostics shared by generation and formal delivery."""

import re

_PLACEHOLDER_WORDS = (
    r"待填(?:入|寫)?|待補(?:充)?|待確認|尚待補充|"
    r"請填寫|未定(?:義)?|TODO|TBD|PLACEHOLDER"
)
_UNRESOLVED_PLACEHOLDER_RE = re.compile(
    rf"(?:【\s*(?:{_PLACEHOLDER_WORDS})[^】]{{0,120}}】|"
    rf"[\(（\[【]\s*(?:{_PLACEHOLDER_WORDS})\s*[\)）\]】]|"
    r"\{\{[^{}]{1,120}\}\}|"
    r"\[\[(?:PLACEHOLDER|TODO|TBD)(?::[^\]]*)?\]\]|"
    r"\b(?:TODO|TBD)\b)",
    re.IGNORECASE,
)

_EXACT_PLACEHOLDER_RE = re.compile(
    rf"^(?:{_PLACEHOLDER_WORDS})$",
    re.IGNORECASE,
)


def is_unresolved_document_value(value: object) -> bool:
    """Return whether one complete field is an unresolved authoring marker.

    This deliberately does not classify a disclosure such as
    ``來源文件未提供此欄位資料`` as a placeholder.  Such a disclosure is
    reviewable content; terse authoring tokens such as ``TBD`` or ``(待填入)``
    are not.
    """
    text = re.sub(r"\s+", "", str(value or "")).strip()
    if not text:
        return False
    if _UNRESOLVED_PLACEHOLDER_RE.fullmatch(text):
        return True
    unwrapped = text.strip("()（）[]【】{}<>〈〉")
    return bool(_EXACT_PLACEHOLDER_RE.fullmatch(unwrapped))


def unresolved_document_placeholders(content: str) -> list[str]:
    return list(dict.fromkeys(
        match.group(0)[:160]
        for match in _UNRESOLVED_PLACEHOLDER_RE.finditer(str(content))
    ))


def document_placeholder_locations(content: str) -> list[dict]:
    """Report every occurrence without changing or rejecting generated content."""
    section = table = ""
    findings = []
    for line_no, line in enumerate(str(content).splitlines(), 1):
        marker = re.match(r"\[\[SECTION:([^\]]+)\]\]", line)
        if marker:
            section, table = marker.group(1), ""
        marker = re.match(r"\[\[TABLE:([^\]]+)\]\]", line)
        if marker:
            table = marker.group(1)
        if "[[END_TABLE]]" in line:
            table = ""
        for match in _UNRESOLVED_PLACEHOLDER_RE.finditer(line):
            findings.append({
                "section_id": section, "table_id": table, "line": line_no,
                "column": match.start() + 1, "placeholder": match.group(0)[:160],
                "preview": line[:240],
            })
    return findings
