from copy import deepcopy

import pytest

from src.bdbu_agent.artifact_delivery import (
    artifact_download_policy,
    categorize_artifact_findings,
)
from src.bdbu_agent.document_findings import (
    document_placeholder_locations,
    is_unresolved_document_value,
)


@pytest.mark.parametrize("nested", [False, True])
def test_saved_blocked_candidate_can_be_reviewed_without_formal_approval(nested):
    audit = {"candidate_only": True, "package_validation": {"status": "valid"},
             "quality_gate": {"status": "failed"},
             "qa_levels": {"status": "blocked", "candidate_downloadable": False,
                           "blocking": [{"message": "尚有 TBD"}]}}
    artifact = {"name": "規格_候選.docx", **({"template_audit": audit} if nested else audit)}
    original = deepcopy(artifact)
    policy = artifact_download_policy(artifact)
    assert policy["blocked"] and policy["draft_allowed"]
    assert policy["reasons"] == ["尚有 TBD"]
    assert artifact == original


@pytest.mark.parametrize("candidate,package", [(False, "valid"), (True, "invalid"), (True, "")])
def test_blocked_formal_or_unverified_package_is_not_enabled(candidate, package):
    artifact = {"name": "formal.docx", "candidate_only": candidate,
                "package_validation": {"status": package},
                "qa_levels": {"status": "blocked"}}
    assert not artifact_download_policy(artifact)["draft_allowed"]


def test_placeholder_diagnostics_preserve_all_occurrences_and_locations():
    content = "[[SECTION:功能表]]\n[[TABLE:functions]]\nTBD | 真實描述 | TBD\n[[END_TABLE]]"
    findings = document_placeholder_locations(content)
    assert len(findings) == 2
    assert all(f["section_id"] == "功能表" and f["table_id"] == "functions" for f in findings)
    assert [f["line"] for f in findings] == [3, 3]
    assert [f["column"] for f in findings] == [1, 14]


@pytest.mark.parametrize(
    "value",
    ["TBD", "todo", "(待填入)", "（待確認）", "【待補：說明】", "[[PLACEHOLDER:x]]"],
)
def test_common_authoring_placeholders_are_detected(value):
    assert is_unresolved_document_value(value)
    assert document_placeholder_locations(
        f"[[SECTION:s]]\n[[TABLE:t]]\n{value}\n[[END_TABLE]]"
    )


def test_explicit_source_gap_disclosure_is_not_misclassified_as_placeholder():
    assert not is_unresolved_document_value("來源文件未提供此欄位資料")


def test_artifact_findings_separate_knowledge_from_document_failures():
    artifact = {
        "name": "spec_候選.docx",
        "template_audit": {
            "warnings": [
                {
                    "code": "knowledge_coverage_needs_review",
                    "severity": "recoverable",
                    "message": "來源支持度不足",
                },
                {
                    "code": "document_cell_round_trip_failed",
                    "severity": "blocking",
                    "message": "表格儲存格未寫入",
                },
            ],
            "qa_levels": {
                "blocking": [{
                    "code": "document_cell_round_trip_failed",
                    "severity": "blocking",
                    "message": "表格儲存格未寫入",
                }],
            },
        },
    }

    groups = categorize_artifact_findings(artifact)

    assert [item["code"] for item in groups["knowledge"]] == [
        "knowledge_coverage_needs_review"
    ]
    assert [item["code"] for item in groups["document"]] == [
        "document_cell_round_trip_failed"
    ]


def test_ui_offers_explicit_draft_without_marking_formal_delivery_passed():
    # Execute just the rendering function: importing app starts model services.
    import ast
    from pathlib import Path
    from unittest.mock import MagicMock

    tree = ast.parse(Path("app.py").read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "render_artifact_download")
    st = MagicMock()
    scope = {"st": st, "artifact_download_policy": artifact_download_policy,
             "categorize_artifact_findings": categorize_artifact_findings,
             "clear_cached_artifact_bytes": lambda *_args: None}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "app.py", "exec"), scope)
    artifact = {"name": "spec_候選.docx", "data": b"verified fixture", "candidate_only": True,
                "package_validation": {"status": "valid"},
                "qa_levels": {"status": "blocked", "candidate_downloadable": False}}
    scope["render_artifact_download"](artifact, "fixture")
    assert "下載候選草稿" in st.download_button.call_args.args[0]
    st.success.assert_not_called()
    st.download_button.reset_mock()
    artifact["package_validation"]["status"] = "invalid"
    scope["render_artifact_download"](artifact, "invalid")
    st.download_button.assert_not_called()
