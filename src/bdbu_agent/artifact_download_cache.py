"""Small bounded session cache for click-to-download artifact bytes."""

from __future__ import annotations

import os
import time
from collections.abc import MutableMapping
from typing import Any


CACHE_PREFIX = "artifact_download_cache:"
try:
    DEFAULT_TTL_SECONDS = max(
        30.0, float(os.getenv("BDBU_ARTIFACT_DOWNLOAD_CACHE_SECONDS", "300"))
    )
except (TypeError, ValueError):
    DEFAULT_TTL_SECONDS = 300.0


def get_cached_artifact_bytes(
    state: MutableMapping[str, Any],
    key: str,
    *,
    expected_sha256: str = "",
    now: float | None = None,
    ttl_seconds: float = DEFAULT_TTL_SECONDS,
) -> bytes | None:
    cache_key = CACHE_PREFIX + key
    entry = state.get(cache_key)
    if not isinstance(entry, dict) or not isinstance(entry.get("data"), bytes):
        state.pop(cache_key, None)
        return None
    current = time.monotonic() if now is None else float(now)
    if current - float(entry.get("loaded_at") or 0.0) > max(1.0, ttl_seconds):
        state.pop(cache_key, None)
        return None
    cached_sha256 = str(entry.get("sha256") or "")
    if expected_sha256 and cached_sha256 and cached_sha256 != expected_sha256:
        state.pop(cache_key, None)
        return None
    return entry["data"]


def cache_artifact_bytes(
    state: MutableMapping[str, Any],
    key: str,
    data: bytes,
    *,
    sha256: str = "",
    now: float | None = None,
) -> None:
    """Keep at most one prepared artifact in one browser session."""

    for candidate in list(state):
        if str(candidate).startswith(CACHE_PREFIX):
            state.pop(candidate, None)
    state[CACHE_PREFIX + key] = {
        "data": data,
        "sha256": sha256,
        "loaded_at": time.monotonic() if now is None else float(now),
    }


def clear_cached_artifact_bytes(state: MutableMapping[str, Any], key: str) -> None:
    state.pop(CACHE_PREFIX + key, None)
