"""Typed, secret-free contracts shared by BDBU workflow implementations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import time
from typing import Any
import uuid

from .protocol_registry import DELIVERY_RESULT, EVIDENCE_PACK, RUN_SPEC, protocol_snapshot


class DeliveryStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WorkflowPhase(StrEnum):
    CREATED = "created"
    PREFLIGHT = "preflight"
    RESEARCH = "research"
    GENERATION = "generation"
    ARTIFACT = "artifact"
    QA = "qa"
    DELIVERY = "delivery"
    COMPLETE = "complete"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RunSpec:
    """Immutable public identity for one run; credentials are never accepted."""

    task_type: str
    model: str
    reasoning_level: str
    response_speed: str
    document_strategy: str
    should_build_file: bool
    requested_format: str
    knowledge_enabled: bool
    web_enabled: bool
    agent_enabled: bool
    computer_use_enabled: bool
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    protocol: str = RUN_SPEC.wire_id
    schema_version: int = RUN_SPEC.version

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class EvidencePack:
    sources: list[dict] = field(default_factory=list)
    knowledge_chunks: list[dict] = field(default_factory=list)
    research_plans: list[dict] = field(default_factory=list)
    protocol: str = EVIDENCE_PACK.wire_id
    schema_version: int = EVIDENCE_PACK.version

    def audit_dict(self) -> dict[str, Any]:
        """Describe evidence ownership without copying full confidential text."""
        return {
            "protocol": self.protocol,
            "schema_version": self.schema_version,
            "source_count": len(self.sources),
            "knowledge_chunk_count": len(self.knowledge_chunks),
            "research_plan_count": len(self.research_plans),
            "source_ids": [
                item.get("citation_id") for item in self.sources
                if item.get("citation_id") is not None
            ],
            "knowledge_ids": [
                item.get("knowledge_id") for item in self.knowledge_chunks
                if item.get("knowledge_id")
            ],
        }


@dataclass(slots=True)
class DeliveryResult:
    status: DeliveryStatus
    artifacts: list[dict] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)
    missing_deliverables: list[dict] = field(default_factory=list)
    protocol: str = DELIVERY_RESULT.wire_id
    schema_version: int = DELIVERY_RESULT.version

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol,
            "schema_version": self.schema_version,
            "status": self.status.value,
            "artifact_count": len(self.artifacts),
            "warnings": list(self.warnings),
            "missing_deliverables": list(self.missing_deliverables),
        }


@dataclass(slots=True)
class WorkflowTrace:
    """Small state machine and stage timer used by every workflow."""

    spec: RunSpec
    phase: WorkflowPhase = WorkflowPhase.CREATED
    stages: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.perf_counter)

    def transition(self, phase: WorkflowPhase, *, detail: str = "") -> None:
        terminal = {
            WorkflowPhase.COMPLETE,
            WorkflowPhase.PARTIAL_SUCCESS,
            WorkflowPhase.FAILED,
            WorkflowPhase.CANCELLED,
        }
        if self.phase in terminal and phase != self.phase:
            raise RuntimeError(f"workflow is already terminal: {self.phase.value}")
        self.phase = phase
        self.stages.append({
            "stage": phase.value,
            "event": "transition",
            "elapsed_seconds": round(time.perf_counter() - self.started_at, 3),
            **({"detail": detail} if detail else {}),
        })

    def record_duration(self, name: str, started: float, **details: Any) -> None:
        self.stages.append({
            "stage": str(name),
            "event": "duration",
            "seconds": round(max(0.0, time.perf_counter() - started), 3),
            **details,
        })

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "elapsed_seconds": round(time.perf_counter() - self.started_at, 3),
            "spec": self.spec.to_dict(),
            "stages": list(self.stages),
            "protocols": protocol_snapshot(),
        }
