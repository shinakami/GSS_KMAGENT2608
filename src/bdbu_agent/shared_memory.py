"""Bounded, auditable selection for large task attachments."""

from __future__ import annotations

import re


def _terms(value: str) -> set[str]:
    text = str(value or "").casefold()
    latin = set(re.findall(r"[a-z0-9_.+/-]{2,}", text))
    runs = re.findall(r"[\u4e00-\u9fff]+", text)
    chinese = {
        run[index:index + 2]
        for run in runs
        for index in range(max(0, len(run) - 1))
    }
    return latin | chinese


def conversation_context(history: list[dict], *, query: str, recent_limit: int | None = None,
                         max_chars: int = 64000, audit: dict | None = None) -> list[dict]:
    """Consider the full conversation independently of response speed.

    Recomputed from the current history branch; edits/reruns cannot retain a
    stale generated memory. Excerpts are not a complete semantic summary.
    """
    valid = [m for m in history if m.get("role") in {"user", "assistant"}
             and isinstance(m.get("content"), str) and m["content"].strip()]
    terms = _terms(query)
    prepared = []
    excerpts = 0
    for message in valid:
        text = message["content"]
        if len(text) > 12000:
            parts = [text[n:n + 1500] for n in range(0, len(text), 1500)]
            ranked = sorted(range(len(parts)), key=lambda n: (-len(terms & _terms(parts[n])), n))
            selected = sorted(set([0, len(parts)-1, *ranked[:5]]))
            text = "[長篇對話原文節錄，原始全文仍保存在對話紀錄]\n" + "\n…\n".join(parts[n] for n in selected)
            excerpts += 1
        prepared.append({"role": message["role"], "content": text})
    bundles = []
    for item in prepared:
        if item["role"] == "user" or not bundles:
            bundles.append([])
        bundles[-1].append(item)
    max_chars = max(0, int(max_chars))
    # Always retain the newest turn, bounded explicitly even when a turn has
    # many assistant messages. Keep both ends rather than silently dropping it.
    if bundles and sum(len(m["content"]) for m in bundles[-1]) > max_chars:
        remaining = max_chars
        bounded = []
        for index, message in enumerate(bundles[-1]):
            allowance = remaining // (len(bundles[-1]) - index)
            content = message["content"]
            if len(content) > allowance:
                marker = "\n[原文節錄]\n"
                if allowance > len(marker):
                    head = (allowance - len(marker)) // 2
                    content = content[:head] + marker + content[-(allowance-len(marker)-head):]
                else:
                    content = content[:allowance]
                excerpts += 1
            remaining -= len(content)
            if content:
                bounded.append({"role": message["role"], "content": content})
        bundles[-1] = bounded
    selected, used = set(), 0
    for i in reversed(range(len(bundles))):
        size = sum(len(m["content"]) for m in bundles[i])
        if selected and used + size > max_chars * 0.7:
            break
        selected.add(i)
        used += size
    ranked = sorted((i for i in range(len(bundles)) if i not in selected),
                    key=lambda i: (-len(terms & _terms("\n".join(m["content"] for m in bundles[i]))), -i))
    for i in ranked:
        size = sum(len(m["content"]) for m in bundles[i])
        if used + size <= max_chars:
            selected.add(i)
            used += size
    result = [m for i in sorted(selected) for m in bundles[i]]
    if audit is not None:
        audit.update(available_messages=len(valid), selected_messages=len(result),
                     omitted_messages=len(valid)-len(result), excerpted_messages=excerpts,
                     selected_characters=used, max_characters=max_chars,
                     scope="same_conversation", speed_independent=True)
    return result
