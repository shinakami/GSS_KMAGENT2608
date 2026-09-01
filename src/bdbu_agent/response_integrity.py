"""Structural completeness checks for streamed Markdown answers."""

from __future__ import annotations

import re


_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$"
)
_THEMATIC_BREAK_RE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_BARE_LIST_RE = re.compile(r"^\s*(?:[-*+]\s*|\d+[.)、]\s*)$")
_DANGLING_LABEL_RE = re.compile(
    r"^\s*(?:[-*+]\s*|\d+[.)、]\s*)?"
    r"(?:\*{1,2})?[^\n。！？!?]{1,100}(?:\*{1,2})?\s*[:：]\s*$"
)
_TRAILING_CONNECTOR_RE = re.compile(
    r"(?:[:：,，;；、(（]|(?:例如|包括|如下|分別為|包含))\s*$",
    re.IGNORECASE,
)
_PUBLIC_REASONING_RE = re.compile(
    r"(?:這表示|這意味著|因此|所以|由此可見|可推得|可推論|反映出|顯示出|"
    r"綜合(?:上述|以上|來看)|相較之下|儘管.{0,60}但|可能導致|主要原因|"
    r"影響在於|代表著|顯示(?:出)?)",
    re.IGNORECASE,
)
_DEPTH_SECTION_TERMS = {
    "conclusion": ("結論", "重點結論", "總結判斷"),
    "evidence": ("關鍵證據", "證據", "資料依據", "事實依據"),
    "reasoning": ("分析與推論", "分析", "推論", "原因分析", "影響分析"),
    "limitations": ("限制與後續觀察", "限制", "不確定性", "風險", "後續觀察"),
}


def _nonempty_lines(text: str) -> list[str]:
    return [line.rstrip() for line in str(text or "").splitlines() if line.strip()]


def audit_response_completeness(text: str) -> dict:
    """Detect service-side semantic truncation even when finish_reason is stop."""
    value = str(text or "")
    lines = _nonempty_lines(value)
    issues: list[dict[str, str]] = []
    if not lines:
        issues.append({"code": "empty_response", "message": "回答為空"})
        return {"complete": False, "status": "incomplete", "issues": issues}

    if value.count("```") % 2:
        issues.append({"code": "unclosed_code_fence", "message": "程式碼區塊未關閉"})
    if value.count("<<<FILE:") > value.count("<<<END_FILE>>>"):
        issues.append({"code": "unclosed_file_block", "message": "檔案區塊未關閉"})

    # Citation pruning can empty an internal section while leaving later
    # sections intact. Detect this semantic truncation anywhere, not just when
    # the final line happens to be a heading.
    raw_lines = value.splitlines()
    for index, line in enumerate(raw_lines):
        heading = re.match(r"^\s*(#{1,6})\s+\S", line)
        if not heading:
            continue
        level = len(heading.group(1))
        body_found = False
        for following in raw_lines[index + 1:]:
            next_heading = re.match(r"^\s*(#{1,6})\s+\S", following)
            if next_heading and len(next_heading.group(1)) <= level:
                break
            if following.strip() and not _THEMATIC_BREAK_RE.fullmatch(following.strip()):
                body_found = True
                break
        if not body_found:
            issues.append({"code": "empty_section", "message": "回答含有未填寫的章節"})
            break

    last = lines[-1].strip()
    if _HEADING_RE.match(last):
        issues.append({"code": "dangling_heading", "message": "回答停在空標題"})
    elif _TABLE_SEPARATOR_RE.fullmatch(last):
        issues.append({"code": "empty_table", "message": "回答停在空表格"})
    elif _BARE_LIST_RE.fullmatch(last):
        issues.append({"code": "empty_list_item", "message": "回答停在空清單項目"})
    elif _DANGLING_LABEL_RE.fullmatch(last):
        issues.append({"code": "dangling_label", "message": "回答停在尚未填寫的標籤"})
    elif _TRAILING_CONNECTOR_RE.search(re.sub(r"\[[Ss]\d+(?:[^\]]*)\]\s*$", "", last)):
        issues.append({"code": "unfinished_sentence", "message": "最後一句尚未完成"})

    # A Markdown table header plus separator but no data row is structurally
    # incomplete even when another heading follows it.
    for index, line in enumerate(lines):
        if not _TABLE_SEPARATOR_RE.fullmatch(line.strip()):
            continue
        previous_is_table = index > 0 and "|" in lines[index - 1]
        next_is_data = index + 1 < len(lines) and "|" in lines[index + 1]
        if not previous_is_table or not next_is_data:
            issues.append({"code": "empty_table", "message": "表格只有欄位或分隔列"})
            break

    deduplicated = list({item["code"]: item for item in issues}.values())
    return {
        "complete": not deduplicated,
        "status": "complete" if not deduplicated else "incomplete",
        "issues": deduplicated,
    }


def audit_response_depth(text: str, *, required: bool = False) -> dict:
    """Audit public answer coverage without exposing or requiring chain-of-thought."""
    value = str(text or "")
    if not required:
        return {
            "required": False,
            "complete": True,
            "status": "not_required",
            "issues": [],
            "sections": {},
            "evidence_claims": 0,
            "public_reasoning_units": 0,
        }

    headings = [
        re.sub(r"^\s*#{1,6}\s+", "", line).strip().casefold()
        for line in value.splitlines()
        if re.match(r"^\s*#{1,6}\s+", line)
    ]
    sections = {
        name: any(any(term.casefold() in heading for term in terms) for heading in headings)
        for name, terms in _DEPTH_SECTION_TERMS.items()
    }
    units = [
        fragment.strip()
        for fragment in re.split(r"(?<=[。！？!?])|\n+", value)
        if len(re.sub(r"\[[Ss]\d+\]", "", fragment).strip(" \t-*#|")) >= 8
    ]
    evidence_claims = sum(
        1 for unit in units if re.search(r"\[[Ss]\d+\]", unit, re.IGNORECASE)
    )
    reasoning_units = sum(1 for unit in units if _PUBLIC_REASONING_RE.search(unit))
    issues: list[dict[str, str]] = []
    labels = {
        "conclusion": "缺少明確結論",
        "evidence": "缺少關鍵證據區塊",
        "reasoning": "缺少分析與推論區塊",
        "limitations": "缺少限制、風險或後續觀察",
    }
    for name, present in sections.items():
        if not present:
            issues.append({"code": f"missing_{name}", "message": labels[name]})
    if evidence_claims < 4:
        issues.append({
            "code": "insufficient_evidence_coverage",
            "message": "受來源支持的關鍵證據少於 4 項",
        })
    if reasoning_units < 2:
        issues.append({
            "code": "insufficient_public_reasoning",
            "message": "證據與結論間的公開分析少於 2 個單位",
        })
    return {
        "required": True,
        "complete": not issues,
        "status": "complete" if not issues else "needs_expansion",
        "issues": issues,
        "sections": sections,
        "evidence_claims": evidence_claims,
        "public_reasoning_units": reasoning_units,
        "substantive_characters": len(re.sub(r"[#*|`\[\]\s]", "", value)),
    }


def remove_orphan_markdown(text: str) -> str:
    """Remove structure left behind after unsupported web claims are pruned."""
    lines = str(text or "").splitlines()
    remove: set[int] = set()

    for index, line in enumerate(lines):
        if not _TABLE_SEPARATOR_RE.fullmatch(line.strip()):
            continue
        previous = index - 1
        while previous >= 0 and not lines[previous].strip():
            previous -= 1
        following = index + 1
        while following < len(lines) and not lines[following].strip():
            following += 1
        previous_is_table = previous >= 0 and "|" in lines[previous]
        next_is_data = following < len(lines) and "|" in lines[following]
        if not previous_is_table or not next_is_data:
            remove.add(index)
            if previous_is_table:
                remove.add(previous)

    cleaned = [line for index, line in enumerate(lines) if index not in remove]
    empty_headings: set[int] = set()
    for index, line in enumerate(cleaned):
        heading = re.match(r"^\s*(#{1,6})\s+\S", line)
        if not heading:
            continue
        level = len(heading.group(1))
        body_found = False
        for following in cleaned[index + 1:]:
            next_heading = re.match(r"^\s*(#{1,6})\s+\S", following)
            if next_heading and len(next_heading.group(1)) <= level:
                break
            if following.strip() and not _THEMATIC_BREAK_RE.fullmatch(following.strip()):
                body_found = True
                break
        if not body_found:
            empty_headings.add(index)
    cleaned = [line for index, line in enumerate(cleaned) if index not in empty_headings]
    while True:
        last_index = next(
            (index for index in range(len(cleaned) - 1, -1, -1) if cleaned[index].strip()),
            -1,
        )
        if last_index < 0:
            return ""
        last = cleaned[last_index].strip()
        if (
            _HEADING_RE.match(last)
            or _TABLE_SEPARATOR_RE.fullmatch(last)
            or _THEMATIC_BREAK_RE.fullmatch(last)
            or _BARE_LIST_RE.fullmatch(last)
            or _DANGLING_LABEL_RE.fullmatch(last)
        ):
            del cleaned[last_index]
            continue
        break

    result = "\n".join(cleaned).strip()
    return re.sub(r"\n{3,}", "\n\n", result)


def join_response_continuation(current: str, continuation: str) -> str:
    """Join streamed continuation turns without corrupting Markdown structure.

    A second model call normally starts at the exact interruption point, but
    model servers do not guarantee that the first/last chunk contains the
    necessary whitespace.  Joining a dangling heading and its body directly,
    for example, turns ``### 結論`` + ``市場...`` into one malformed heading.
    """
    left = str(current or "")
    right = str(continuation or "")
    if not left:
        return right
    if not right:
        return left
    if left[-1].isspace() or right[0].isspace():
        return left + right

    lines = _nonempty_lines(left)
    last = lines[-1].strip() if lines else ""
    if (
        _HEADING_RE.match(last)
        or _TABLE_SEPARATOR_RE.fullmatch(last)
        or _BARE_LIST_RE.fullmatch(last)
    ):
        separator = "\n"
    elif _DANGLING_LABEL_RE.fullmatch(last) or _TRAILING_CONNECTOR_RE.search(last):
        separator = " "
    else:
        separator = ""
    return left.rstrip() + separator + right.lstrip()
