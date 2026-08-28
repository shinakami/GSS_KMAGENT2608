from pathlib import Path

import pytest

from src.bdbu_agent import attachment_staging
from src.bdbu_agent.attachment_staging import (
    AttachmentStagingError,
    stage_uploaded_files,
)


class FakeUpload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def test_stage_uploaded_files_returns_durable_descriptors(tmp_path):
    staged = stage_uploaded_files(
        [FakeUpload("one.txt", b"one"), FakeUpload("two.txt", b"two")],
        tmp_path,
    )

    assert [item["name"] for item in staged] == ["one.txt", "two.txt"]
    assert all(Path(item["path"]).is_file() for item in staged)


def test_stage_uploaded_files_fails_whole_submission_instead_of_dropping_file(
    tmp_path, monkeypatch
):
    def fake_save(upload, _folder):
        if upload.name == "bad.txt":
            raise OSError("disk full")
        target = tmp_path / upload.name
        target.write_bytes(upload.getvalue())
        return target

    monkeypatch.setattr(attachment_staging, "save_uploaded_file", fake_save)

    with pytest.raises(AttachmentStagingError, match="bad.txt") as raised:
        stage_uploaded_files(
            [FakeUpload("good.txt", b"ok"), FakeUpload("bad.txt", b"no")],
            tmp_path,
        )

    assert "disk full" in str(raised.value)
