"""Persistent, content-addressed Word template compilation manifests."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .document_ir import template_id as calculate_template_id
from .office_toolchain import (
    extract_docx_section_map,
    extract_docx_template_schema,
    preflight_docx_template,
)
from .protocol_registry import TEMPLATE_MANIFEST


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(slots=True)
class CompiledTemplate:
    data: bytes
    template_id: str
    preflight: dict[str, Any]
    manifest: dict[str, Any]
    cache_hit: bool = False


class TemplateManifestStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, source_sha256: str) -> tuple[Path, Path]:
        return self.root / f"{source_sha256}.json", self.root / f"{source_sha256}.docx"

    def load(self, source_data: bytes) -> CompiledTemplate | None:
        source_sha = _sha256(source_data)
        metadata_path, document_path = self._paths(source_sha)
        try:
            manifest = json.loads(metadata_path.read_text(encoding="utf-8"))
            data = document_path.read_bytes()
        except (FileNotFoundError, OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
        if (
            manifest.get("protocol") != TEMPLATE_MANIFEST.wire_id
            or int(manifest.get("schema_version") or 0) != TEMPLATE_MANIFEST.version
            or manifest.get("source_sha256") != source_sha
            or manifest.get("compiled_sha256") != _sha256(data)
        ):
            return None
        preflight = dict(manifest.get("preflight") or {})
        if not preflight.get("compatible"):
            return None
        return CompiledTemplate(
            data=data,
            template_id=str(manifest.get("template_id") or calculate_template_id(data)),
            preflight=preflight,
            manifest=manifest,
            cache_hit=True,
        )

    def save(self, source_data: bytes, compiled: CompiledTemplate) -> None:
        source_sha = _sha256(source_data)
        metadata_path, document_path = self._paths(source_sha)
        _atomic_write(document_path, compiled.data)
        _atomic_write(
            metadata_path,
            json.dumps(compiled.manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8"),
        )


def compile_template(
    data: bytes,
    name: str,
    *,
    store: TemplateManifestStore | None = None,
) -> CompiledTemplate:
    """Compile and cache one template before any model generation begins."""
    if store:
        cached = store.load(data)
        if cached is not None:
            cached.preflight["name"] = name
            cached.manifest["name"] = name
            return cached
    preflight = preflight_docx_template(data, name)
    compiled_data = preflight.pop("compiled_data", None)
    if not isinstance(compiled_data, bytes):
        compiled_data = data
    template_identity = calculate_template_id(compiled_data)
    manifest = {
        "protocol": TEMPLATE_MANIFEST.wire_id,
        "schema_version": TEMPLATE_MANIFEST.version,
        "name": name,
        "source_sha256": _sha256(data),
        "compiled_sha256": _sha256(compiled_data),
        "template_id": template_identity,
        "preflight": dict(preflight),
        "section_schema": (
            extract_docx_template_schema(compiled_data) if preflight.get("compatible") else {}
        ),
        "section_map": (
            extract_docx_section_map(compiled_data) if preflight.get("compatible") else []
        ),
    }
    compiled = CompiledTemplate(
        data=compiled_data,
        template_id=template_identity,
        preflight=preflight,
        manifest=manifest,
    )
    if store and preflight.get("compatible"):
        store.save(data, compiled)
    return compiled
