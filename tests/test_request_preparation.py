from src.bdbu_agent.request_preparation import prepare_request_in_background


class FakeKnowledgeIndex:
    def __init__(self):
        self.refreshed = False
        self.searched = False

    def refresh(self, folder):
        self.refreshed = True
        return {"errors": [], "files": 1, "chunks": 1}

    def search_many(self, queries, **_kwargs):
        self.searched = True
        return [{
            "knowledge_id": "K123456789ABC",
            "source": "knowledge.txt",
            "location": "",
            "text": "BDBU 知識內容",
            "score": 0.8,
        }]


def test_costly_attachment_and_knowledge_preparation_runs_through_background_function(tmp_path):
    attachment = tmp_path / "input.txt"
    attachment.write_text("附件內容", encoding="utf-8")
    knowledge = FakeKnowledgeIndex()
    events = []
    prepared = prepare_request_in_background(
        prompt="依知識庫回答",
        is_chat=False,
        system_prompt="system",
        behavior_prompt="behavior",
        capability_prompt="capability",
        history_messages=[],
        attachments=[{
            "name": attachment.name,
            "path": str(attachment),
            "role": "reference",
            "source": "upload",
        }],
        external_tool_context="",
        task_route={"task_type": "knowledge_query"},
        format_choice="自動判斷",
        knowledge_index=knowledge,
        kb_dir=tmp_path,
        top_k=8,
        report=lambda *args, **kwargs: events.append((args, kwargs)),
        cancelled=lambda: False,
    )
    assert knowledge.refreshed and knowledge.searched
    assert "附件內容" in str(prepared["request_messages"])
    assert "BDBU 知識內容" in str(prepared["request_messages"])
    assert events

