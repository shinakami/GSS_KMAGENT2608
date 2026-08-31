from pathlib import Path

import pytest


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
