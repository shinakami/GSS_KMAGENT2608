"""Session-scoped identities that survive missing Streamlit state entries."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
import uuid


APPROVAL_SESSION_NONCE_KEY = "approval_session_nonce"


def ensure_approval_session_nonce(
    state: MutableMapping,
    *,
    factory: Callable[[], str] | None = None,
) -> str:
    """Return the approval owner nonce, recreating it after state is cleared.

    Streamlit's Clear cache action clears Session State as well as cached data.
    Timed fragments can run before the next full script run, so every caller
    must be able to restore this required session value at its point of use.
    """
    current = state.get(APPROVAL_SESSION_NONCE_KEY)
    if current:
        return str(current)
    value = str((factory or (lambda: uuid.uuid4().hex))())
    state[APPROVAL_SESSION_NONCE_KEY] = value
    return value
