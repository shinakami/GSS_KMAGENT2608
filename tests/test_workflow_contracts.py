from src.bdbu_agent.protocol_registry import DOCUMENT_IR, protocol_snapshot
from src.bdbu_agent.workflow_contracts import (
    DeliveryResult,
    DeliveryStatus,
    EvidencePack,
    RunSpec,
    WorkflowPhase,
    WorkflowTrace,
)


def _spec() -> RunSpec:
    return RunSpec(
        task_type="knowledge_document",
        model="gpt-oss-20b",
        reasoning_level="中",
        response_speed="平衡",
        document_strategy="完整內容優先",
        should_build_file=True,
        requested_format="Word 文件 (.docx)",
        knowledge_enabled=True,
        web_enabled=False,
        agent_enabled=False,
        computer_use_enabled=False,
    )


def test_workflow_contracts_are_secret_free_and_versioned():
    spec = _spec()
    payload = spec.to_dict()
    assert "api_key" not in payload
    assert payload["protocol"] == "run-spec-v1"
    assert protocol_snapshot()["document_ir"]["version"] == DOCUMENT_IR.version


def test_workflow_trace_rejects_transition_after_terminal_state():
    trace = WorkflowTrace(_spec())
    trace.transition(WorkflowPhase.PREFLIGHT)
    trace.transition(WorkflowPhase.COMPLETE)
    try:
        trace.transition(WorkflowPhase.QA)
    except RuntimeError as exc:
        assert "terminal" in str(exc)
    else:
        raise AssertionError("terminal workflow accepted another phase")


def test_evidence_and_partial_delivery_are_first_class_contracts():
    evidence = EvidencePack(
        sources=[{"citation_id": 7, "full_text": "private detail"}],
        knowledge_chunks=[{"knowledge_id": "KAAAAAAAAAAAA", "text": "private detail"}],
    ).audit_dict()
    assert evidence["source_ids"] == [7]
    assert evidence["knowledge_ids"] == ["KAAAAAAAAAAAA"]
    assert "private detail" not in str(evidence)
    delivery = DeliveryResult(
        DeliveryStatus.PARTIAL_SUCCESS,
        missing_deliverables=[{"requested_name": "missing.pdf"}],
    ).to_dict()
    assert delivery["status"] == "partial_success"
