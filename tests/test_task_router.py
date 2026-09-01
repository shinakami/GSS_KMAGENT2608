from src.bdbu_agent.task_router import route_task


def test_template_document_skips_unneeded_web_and_agent_loop():
    route = route_task(
        "依附件名稱、格式、字體大小與排版輸出兩個 Word 檔案",
        is_chat=False,
        web_requested=True,
        attachment_names=["需求規格書.docx", "設計規格書.docx"],
        knowledge_available=True,
    )
    assert route["task_type"] == "template_document"
    assert route["use_web"] is False
    assert route["use_agent_loop"] is False
    assert route["recommended_rounds"] == 1


def test_template_document_keeps_web_when_explicitly_requested():
    route = route_task(
        "維持範本排版，並搜尋網路取得最新法規後輸出 Word",
        is_chat=False,
        web_requested=True,
        attachment_names=["範本.docx"],
        knowledge_available=True,
    )
    assert route["use_web"] is True


def test_knowledge_answer_uses_short_agent_route():
    route = route_task(
        "擴展窗口法在哪個文件提到",
        is_chat=False,
        web_requested=False,
        knowledge_available=True,
    )
    assert route["task_type"] == "knowledge_answer"
    assert route["recommended_rounds"] == 1
    assert route["use_agent_loop"] is False


def test_web_lookup_uses_fast_route_by_default():
    route = route_task(
        "整理目前市場最新資訊並附上來源",
        is_chat=True,
        web_requested=True,
    )
    assert route["task_type"] == "quick_web_lookup"
    assert route["use_web"] is True
    assert route["citation_validation"] is True
    assert route["web_mode"] == "quick"
    assert route["use_agent_loop"] is False


def test_complete_response_setting_uses_deep_web_retrieval_contract():
    route = route_task(
        "請總結今日台股",
        is_chat=True,
        web_requested=True,
        response_speed="完整",
        reasoning_level="高",
        research_mode="深度研究",
    )

    assert route["task_type"] == "deep_research"
    assert route["web_mode"] == "deep"
    assert route["depth_contract"] is True
    assert "研究模式指定為深度研究" in "；".join(route["reasons"])


def test_complete_answer_length_does_not_force_deep_research():
    route = route_task(
        "請查今天的公告",
        is_chat=True,
        web_requested=True,
        response_speed="完整",
        reasoning_level="高",
        research_mode="快速查詢",
    )

    assert route["task_type"] == "quick_web_lookup"


def test_explicit_deep_research_uses_multi_step_route():
    route = route_task(
        "請針對台灣人口變化進行深入研究與趨勢分析",
        is_chat=True,
        web_requested=True,
    )
    assert route["task_type"] == "deep_research"
    assert route["web_mode"] == "deep"
    assert route["use_agent_loop"] is True


def test_office_attachment_alone_is_input_not_document_output():
    route = route_task(
        "請摘要這份 PDF 的重點",
        is_chat=False,
        web_requested=False,
        attachment_names=["會議資料.pdf"],
        knowledge_available=True,
    )

    assert route["task_type"] == "knowledge_answer"
    assert route["use_agent_loop"] is False


def test_attachment_layout_output_still_routes_to_template_document():
    route = route_task(
        "請依照附件排版輸出 Word 文件",
        is_chat=False,
        web_requested=False,
        attachment_names=["原始.docx"],
        knowledge_available=True,
    )

    assert route["task_type"] == "template_document"


def test_knowledge_summary_wording_routes_to_pdf_document_creation():
    route = route_task(
        "請幫我整理需求訪談會議紀錄以及專案工作計畫書，並總結成一份PDF",
        is_chat=False,
        web_requested=False,
        knowledge_available=True,
    )

    assert route["task_type"] == "knowledge_document"
    assert route["use_agent_loop"] is False
