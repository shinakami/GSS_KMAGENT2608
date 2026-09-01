from src.bdbu_agent.response_integrity import (
    audit_response_completeness,
    audit_response_depth,
    join_response_continuation,
    remove_orphan_markdown,
)


def test_detects_semantic_truncation_after_stop_shaped_markdown():
    audit = audit_response_completeness(
        "### 個股表現\n* **下跌個股**："
    )

    assert audit["complete"] is False
    assert {item["code"] for item in audit["issues"]} == {"dangling_label"}


def test_detects_empty_markdown_table_even_when_more_headings_follow():
    audit = audit_response_completeness(
        "### 詳細行情\n| 指數 | 漲跌 |\n| :--- | :--- |\n### 結論"
    )

    codes = {item["code"] for item in audit["issues"]}
    assert "empty_table" in codes
    assert "dangling_heading" in codes


def test_detects_and_removes_empty_internal_section_after_citation_pruning():
    text = """### 結論
台股有行情 [S1]。
### 分析與推論

### 限制與後續觀察
本次檢索未取得美股來源。"""

    assert "empty_section" in {
        item["code"] for item in audit_response_completeness(text)["issues"]
    }
    cleaned = remove_orphan_markdown(text)
    assert "### 分析與推論" not in cleaned
    assert "### 限制與後續觀察" in cleaned


def test_remove_orphan_markdown_cleans_pruned_answer_tail():
    text = """台股指數低於昨日收盤 [S1]。

---

### 詳細行情
#### 1. 市場指數
| :--- | :--- | :--- |
#### 2. 個股重點
* **下跌個股**：
"""

    cleaned = remove_orphan_markdown(text)

    assert cleaned == "台股指數低於昨日收盤 [S1]。"
    assert audit_response_completeness(cleaned)["complete"] is True


def test_continuation_join_preserves_heading_and_label_structure():
    assert join_response_continuation("### 結論", "市場承壓。") == "### 結論\n市場承壓。"
    assert (
        join_response_continuation("* **下跌個股**：", "南亞下跌 3.08%。")
        == "* **下跌個股**： 南亞下跌 3.08%。"
    )


def test_complete_web_depth_requires_evidence_reasoning_and_limits():
    short = audit_response_depth(
        "### 證據與推論摘要\n指數下跌 [S1]。個股上漲 [S2]。",
        required=True,
    )
    assert short["complete"] is False
    assert {item["code"] for item in short["issues"]} >= {
        "missing_conclusion",
        "missing_limitations",
        "insufficient_public_reasoning",
    }

    complete = audit_response_depth(
        """### 結論
市場短線承壓 [S1]。
### 關鍵證據
指數下跌 [S1]。成交量增加 [S2]。外資賣超 [S3]。科技股走弱 [S4]。
### 分析與推論
這表示賣壓並非單一個股現象 [S2]。因此短線波動風險提高 [S3]。
### 限制與後續觀察
仍需觀察後續國際市場與匯率變化 [S4]。""",
        required=True,
    )
    assert complete["complete"] is True


def test_public_reasoning_recognizes_plain_showing_wording():
    audit = audit_response_depth(
        """### 結論
市場偏強 [S1]。
### 關鍵證據
指數上漲 [S1]。成交量增加 [S2]。電子股走強 [S3]。外資買超 [S4]。
### 分析與推論
上述資料顯示市場買盤增強 [S2]。這反映出風險偏好上升 [S3]。
### 限制與後續觀察
仍需觀察收盤結果 [S4]。""",
        required=True,
    )

    assert audit["public_reasoning_units"] == 2
    assert "insufficient_public_reasoning" not in {
        item["code"] for item in audit["issues"]
    }
