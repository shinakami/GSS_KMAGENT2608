"""Durably stage UI uploads before background parsing begins."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .document_loader import save_uploaded_file


class AttachmentStagingError(ValueError):
    """Raised when one or more selected attachments could not be staged."""

    def __init__(self, failures: list[str]):
        self.failures = list(failures)
        super().__init__("附件無法安全儲存：" + "；".join(self.failures))


def stage_uploaded_files(uploaded_files: Iterable[object], folder: Path) -> list[dict]:
    """Save every upload atomically and return persistence-safe descriptors.

    The operation is all-or-error from the caller's perspective: a task must
    never claim an attachment was supplied when that attachment has no durable
    path. Successfully content-addressed files may remain for a later retry.
    """

    staged: list[dict] = []
    failures: list[str] = []
    for uploaded in uploaded_files:
        name = Path(str(getattr(uploaded, "name", "attachment"))).name
        try:
            path = save_uploaded_file(uploaded, folder).resolve()
            staged.append({"name": name, "path": str(path)})
        except Exception as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")
    if failures:
        raise AttachmentStagingError(failures)
    return staged
