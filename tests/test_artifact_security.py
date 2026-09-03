from src.bdbu_agent.artifact_builder import _safe_spreadsheet_cell


def test_spreadsheet_formula_triggers_are_literal_by_default(monkeypatch):
    monkeypatch.delenv("BDBU_ALLOW_GENERATED_FORMULAS", raising=False)
    assert _safe_spreadsheet_cell("=HYPERLINK(\"https://evil.example\")").startswith("'")
    assert _safe_spreadsheet_cell("@SUM(A1:A2)").startswith("'")
    assert _safe_spreadsheet_cell("+cmd|' /C calc'!A0").startswith("'")
    assert _safe_spreadsheet_cell("-42.5") == "-42.5"


def test_spreadsheet_formulas_require_explicit_administrator_opt_in(monkeypatch):
    monkeypatch.setenv("BDBU_ALLOW_GENERATED_FORMULAS", "true")
    assert _safe_spreadsheet_cell("=SUM(A1:A2)") == "=SUM(A1:A2)"
