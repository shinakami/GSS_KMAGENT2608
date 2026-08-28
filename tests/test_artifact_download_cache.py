from src.bdbu_agent.artifact_download_cache import (
    CACHE_PREFIX,
    cache_artifact_bytes,
    clear_cached_artifact_bytes,
    get_cached_artifact_bytes,
)


def test_download_cache_keeps_only_one_artifact_and_expires():
    state = {}
    cache_artifact_bytes(state, "first", b"a", sha256="a", now=10)
    assert get_cached_artifact_bytes(
        state, "first", expected_sha256="a", now=11, ttl_seconds=5
    ) == b"a"

    cache_artifact_bytes(state, "second", b"b", sha256="b", now=12)
    assert CACHE_PREFIX + "first" not in state
    assert get_cached_artifact_bytes(
        state, "second", expected_sha256="b", now=20, ttl_seconds=5
    ) is None


def test_download_cache_rejects_wrong_artifact_identity_and_can_clear():
    state = {}
    cache_artifact_bytes(state, "artifact", b"payload", sha256="expected", now=1)
    assert get_cached_artifact_bytes(
        state, "artifact", expected_sha256="other", now=2
    ) is None

    cache_artifact_bytes(state, "artifact", b"payload", now=3)
    clear_cached_artifact_bytes(state, "artifact")
    assert not state
