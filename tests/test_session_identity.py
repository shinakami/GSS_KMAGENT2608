from src.bdbu_agent.session_identity import (
    APPROVAL_SESSION_NONCE_KEY,
    ensure_approval_session_nonce,
)


def test_approval_nonce_is_recreated_after_session_state_is_cleared():
    state = {}

    first = ensure_approval_session_nonce(state, factory=lambda: "first-session")
    state.clear()
    restored = ensure_approval_session_nonce(state, factory=lambda: "restored-session")

    assert first == "first-session"
    assert restored == "restored-session"
    assert state[APPROVAL_SESSION_NONCE_KEY] == "restored-session"


def test_existing_approval_nonce_is_stable_across_fragment_calls():
    state = {APPROVAL_SESSION_NONCE_KEY: "existing-session"}

    value = ensure_approval_session_nonce(
        state,
        factory=lambda: (_ for _ in ()).throw(AssertionError("must not replace nonce")),
    )

    assert value == "existing-session"
