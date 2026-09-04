"""Single source of truth for durable BDBU workflow protocol versions.

Changing one of these values invalidates or migrates persisted work.  Keeping
the versions here prevents prompts, checkpoints and writers from silently
drifting apart.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ProtocolVersion:
    name: str
    version: int
    wire_id: str
    durable: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


DOCUMENT_IR = ProtocolVersion("document_ir", 2, "document-ir-v1")
DOCUMENT_SECTION = ProtocolVersion(
    "document_section", 3, "document-section-ir-v5-evidence-scope"
)
DOCUMENT_CHECKPOINT = ProtocolVersion(
    "document_checkpoint", 4, "document-json-v4-contract-fingerprint"
)
LEGACY_CHAPTER_TEXT = ProtocolVersion("legacy_chapter_text", 3, "chapter-generation-v3")
TEMPLATE_MANIFEST = ProtocolVersion(
    "template_manifest", 4, "template-manifest-v4-font-fallback"
)
RUN_SPEC = ProtocolVersion("run_spec", 1, "run-spec-v1")
EVIDENCE_PACK = ProtocolVersion("evidence_pack", 1, "evidence-pack-v1")
DELIVERY_RESULT = ProtocolVersion("delivery_result", 1, "delivery-result-v1")


PROTOCOLS = {
    item.name: item
    for item in (
        DOCUMENT_IR,
        DOCUMENT_SECTION,
        DOCUMENT_CHECKPOINT,
        LEGACY_CHAPTER_TEXT,
        TEMPLATE_MANIFEST,
        RUN_SPEC,
        EVIDENCE_PACK,
        DELIVERY_RESULT,
    )
}


def protocol_snapshot() -> dict[str, dict]:
    """Return a JSON-safe protocol inventory for run audits and diagnostics."""
    return {name: item.to_dict() for name, item in PROTOCOLS.items()}
