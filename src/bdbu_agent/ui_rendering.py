"""Small, mode-independent Streamlit presenters.

Keeping these presenters outside ``app.py`` prevents one diagnostic panel from
depending on loop variables created by another panel during a Streamlit rerun.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def render_web_sources(ui: Any, sources: Sequence[Mapping[str, Any]] | None) -> None:
    """Render web sources without leaking the current source into other panels."""
    normalized_sources = list(sources or [])
    if not normalized_sources:
        return

    with ui.expander(f"🌐 網路來源（{len(normalized_sources)}）"):
        for index, source in enumerate(normalized_sources, 1):
            citation_id = source.get("citation_id", index)
            quality = (
                f"品質：{source.get('quality_label', '未評分')} "
                f"{source.get('quality_score', '')}"
            )
            fetch = "已讀取全文" if source.get("fetch_status") == "ok" else "僅搜尋摘要"
            version = source.get("source_version")
            version_label = f" v{version}" if version else ""
            snapshot_label = ""
            if "source_snapshot_complete" in source:
                snapshot_label = (
                    "完整快照"
                    if source.get("source_snapshot_complete")
                    else f"截斷快照（{int(source.get('source_snapshot_chars') or 0):,} 字）"
                )
            integrity = f"｜{snapshot_label}" if snapshot_label else ""
            adoption = source.get("adoption_status", "legacy")
            conflict = source.get("conflict_status", "clear")
            title = str(source.get("title") or source.get("url") or "未命名來源")
            url = str(source.get("url") or "")
            ui.markdown(
                f"**[S{citation_id}{version_label}] [{title}]({url})**  \n"
                f"{quality}｜{fetch}{integrity}｜採用：{adoption}｜矛盾：{conflict}  \n"
                f"{source.get('snippet', '')}"
            )
            dimensions = source.get("quality_dimensions") or {}
            if dimensions:
                ui.caption(
                    "五維品質："
                    + "｜".join(f"{key} {value}" for key, value in dimensions.items())
                )


def render_timing_monitor(
    ui: Any,
    preparation: Mapping[str, Any] | None,
    workflow_timing: Mapping[str, Any] | None,
) -> None:
    """Render timing data independently from web-source state."""
    preparation = dict(preparation or {})
    workflow_timing = dict(workflow_timing or {})
    if not preparation and not workflow_timing:
        return

    total = float(preparation.get("total_seconds", 0) or 0) + float(
        workflow_timing.get("total_seconds", 0) or 0
    )
    with ui.expander(f"⏱️ 階段延遲監控｜總計 {total:.1f} 秒"):
        rows: list[dict[str, Any]] = []
        for item in preparation.get("stages", []):
            rows.append({"階段": f"前處理／{item.get('stage', '')}", "秒數": item.get("seconds", 0)})
        for item in workflow_timing.get("stages", []):
            rows.append({"階段": item.get("stage", ""), "秒數": item.get("seconds", 0)})
        for index, item in enumerate(workflow_timing.get("model_calls", []), 1):
            rows.append({"階段": f"模型呼叫 {index}／佇列等待", "秒數": item.get("queue_wait_seconds", 0)})
            rows.append({"階段": f"模型呼叫 {index}／首字", "秒數": item.get("first_text_seconds", 0)})
            rows.append({"階段": f"模型呼叫 {index}／完成", "秒數": item.get("total_seconds", 0)})
        if rows:
            ui.dataframe(rows, use_container_width=True, hide_index=True)
