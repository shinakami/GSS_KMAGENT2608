from pathlib import Path
import sys

import pytest


@pytest.fixture(autouse=True)
def restore_python_entrypoint_after_ui_test():
    """AppTest replaces __main__; Windows spawn must not replay the tested app."""
    original = sys.modules.get("__main__")
    try:
        yield
    finally:
        if original is not None:
            sys.modules["__main__"] = original


@pytest.fixture(autouse=True)
def isolated_model_queue_database(tmp_path: Path, monkeypatch):
    """Prevent one interrupted test run from delaying later tests via stale leases."""
    monkeypatch.setenv("BDBU_MODEL_QUEUE_DB", str(tmp_path / "model_queue.sqlite3"))
    monkeypatch.setenv("BDBU_TELEMETRY_DATABASE", str(tmp_path / "telemetry.sqlite3"))
    monkeypatch.setenv(
        "BDBU_TEMPLATE_MANIFEST_DIRECTORY", str(tmp_path / "template_manifests")
    )
    monkeypatch.setenv("BDBU_WEB_QUERY_CACHE_DB", str(tmp_path / "web_query_cache.sqlite3"))
    monkeypatch.setenv("BDBU_WEB_INDEX_DATABASE", str(tmp_path / "web_evidence.sqlite3"))
    monkeypatch.setenv(
        "BDBU_PREPROCESSING_CACHE_DB", str(tmp_path / "preprocessing_cache.sqlite3")
    )
    monkeypatch.setenv(
        "BDBU_MODEL_CAPABILITY_DB", str(tmp_path / "model_capabilities.sqlite3")
    )
    # Unit tests must never discover a developer's real .env and call the live
    # embedding endpoint while validating citation or retrieval fallbacks.
    monkeypatch.delenv("LOCAL_EMBEDDING_MODEL", raising=False)


def _production_template_candidates() -> list[Path]:
    root = Path(__file__).parents[1]
    candidates = [
        Path.home() / "Downloads" / "CP4111F03-系統需求分析規格書v5.1.docx",
        Path.home() / "Downloads" / "CP4111F03-系統需求分析規格書_藥品供應AI智慧監測系統.docx",
    ]
    candidates.extend(sorted(
        (root / ".bdbu_data" / "task_inputs").glob("CP4111F03-系統需求分析規格書v5.1*.docx")
    ))
    return [
        path for path in candidates
        if path.is_file() and "產出" not in path.stem and not path.stem.endswith("_QA")
    ]


@pytest.fixture
def cp4111_template_path() -> Path:
    candidates = _production_template_candidates()
    if not candidates:
        pytest.skip("real CP4111F03 template fixture is not available")
    return candidates[0]


@pytest.fixture
def cp4111_verified_output_path() -> Path:
    path = (
        Path(__file__).parents[1]
        / ".bdbu_data" / "audit" / "CP4111F03_BDBU_roundtrip_verified.docx"
    )
    if not path.is_file():
        pytest.skip("verified CP4111F03 DOCX lineage fixture is not available")
    return path
