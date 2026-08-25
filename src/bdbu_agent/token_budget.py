"""Model-aware input budgeting without imposing a user-visible output cap."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re


@dataclass(frozen=True, slots=True)
class TokenBudget:
    model: str
    context_window: int
    reserved_output_tokens: int
    protocol_reserve_tokens: int
    safety_reserve_tokens: int
    max_input_tokens: int

    def to_dict(self) -> dict:
        return asdict(self)


def _bounded_int(value: object, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(minimum, min(maximum, parsed))


def _model_env_key(model: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", str(model).upper()).strip("_")


def budget_for_model(
    model: str,
    *,
    requested_output_tokens: int | None = None,
    structured: bool = False,
    document: bool = False,
) -> TokenBudget:
    """Return a safe input budget while leaving output length under model control.

    ``reserved_output_tokens`` protects the context window; it is not sent as a
    ``max_tokens`` cap unless the caller explicitly supplied one.
    """
    model_key = _model_env_key(model)
    context_window = _bounded_int(
        os.getenv(f"LOCAL_LLM_CONTEXT_{model_key}")
        or os.getenv("LOCAL_LLM_CONTEXT_TOKENS"),
        65_536,
        8_192,
        2_000_000,
    )
    default_output = 16_384 if document else 8_192
    output_reserve = _bounded_int(
        requested_output_tokens if requested_output_tokens is not None else default_output,
        default_output,
        1_024,
        max(1_024, context_window // 2),
    )
    protocol_reserve = 2_048 if structured else 1_024
    safety_reserve = max(2_048, int(context_window * 0.08))
    max_input = context_window - output_reserve - protocol_reserve - safety_reserve
    max_input = max(4_096, min(max_input, context_window - 2_048))
    return TokenBudget(
        model=str(model),
        context_window=context_window,
        reserved_output_tokens=output_reserve,
        protocol_reserve_tokens=protocol_reserve,
        safety_reserve_tokens=safety_reserve,
        max_input_tokens=max_input,
    )

