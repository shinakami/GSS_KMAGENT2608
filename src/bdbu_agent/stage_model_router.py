"""Thin stage adapter around the project's authoritative model router."""

from __future__ import annotations

import os
from pathlib import Path
import re

from .model_router import AUTO_MODEL, select_model_for_task


_PROFILE_BY_STAGE = {
    "chat": "chat",
    "knowledge_rerank": "chat",
    "citation_repair": "chat",
    "document_draft": "document",
    "document_structure": "document",
    "document_repair": "document",
    "document_qa": "document",
}


def _env_name(stage: str) -> str:
    suffix = re.sub(r"[^A-Z0-9]+", "_", stage.upper()).strip("_")
    return f"BDBU_STAGE_MODEL_{suffix}"


def select_stage_model(
    stage: str,
    primary_model: str,
    fallback_models: list[str] | None = None,
    *,
    benchmark_path: Path | None = None,
    base_url: str | None = None,
) -> dict:
    """Return a transparent route without duplicating ranking policy."""
    candidates = list(dict.fromkeys(
        item for item in [primary_model, *(fallback_models or [])] if str(item).strip()
    ))
    override = os.getenv(_env_name(stage), "").strip()
    if override and override in candidates:
        return {"stage": stage, "model": override, "reason": "stage environment override"}
    if os.getenv("BDBU_STAGE_MODEL_ROUTING", "true").strip().casefold() in {"0", "false", "no", "off"}:
        return {"stage": stage, "model": primary_model, "reason": "stage routing disabled"}
    profile_name = _PROFILE_BY_STAGE.get(stage, "aggregate")
    structured = stage in {"document_structure", "document_repair", "document_qa"}
    target = benchmark_path or Path(
        os.getenv("BDBU_MODEL_BENCHMARK_PATH", ".bdbu_data/model_benchmarks.json")
    )
    selected, audit = select_model_for_task(
        AUTO_MODEL,
        candidates,
        {
            "task_type": (
                "knowledge_document" if profile_name == "document" else "chat"
            )
        },
        benchmarks_path=target,
        workload_profile=profile_name,
        structured_output=structured,
        base_url=base_url,
    )
    return {**audit, "stage": stage, "model": selected, "candidates": candidates}
