from src.bdbu_agent.document_checkpoints import DocumentCheckpointStore, document_run_key


def test_document_checkpoints_round_trip_and_stable_key(tmp_path):
    templates = [{"name": "template.docx", "data": b"template"}]
    first = document_run_key("request", "model", templates)
    second = document_run_key("request", "model", templates)
    store = DocumentCheckpointStore(tmp_path / "checkpoints.sqlite3")

    store.save(first, 0, 0, ["chapter1"], "chapter content")

    assert first == second
    assert store.load(first, 0, 0) == "chapter content"
    assert store.progress(first)["completed"] == 1
