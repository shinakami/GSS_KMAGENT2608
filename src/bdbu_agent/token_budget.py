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
    base_url: object = "",
    requested_output_tokens: int | None = None,
    structured: bool = False,
    document: bool = False,
) -> TokenBudget:
    """Return a safe input budget while leaving output length under model control.

    ``reserved_output_tokens`` protects the context window; it is not sent as a
    ``max_tokens`` cap unless the caller explicitly supplied one.
    """
    model_key = _model_env_key(model)
    configured_context = (
        os.getenv(f"LOCAL_LLM_CONTEXT_{model_key}")
        or os.getenv("LOCAL_LLM_CONTEXT_TOKENS")
    )
    observed_context = None
    if not configured_context:
        try:
            from .model_capabilities import capability_value
            observed_context = capability_value(base_url, model, "context_window")
        except Exception:
            observed_context = None
    context_window = _bounded_int(
        configured_context or observed_context,
        65_536,
        8_192,
        2_000_000,
    )
    default_output = 16_384 if document else 8_192
    protocol_reserve = min(2_048 if structured else 1_024, max(512, context_window // 8))
    safety_reserve = min(max(2_048, int(context_window * 0.08)), max(1_024, context_window // 4))
    # Keep a real input allowance even for explicitly configured small-context
    # models.  The previous independent 4K floor could make the four budget
    # components add up to more than the context window (12,288 for an 8K
    # structured-document model).
    minimum_input = max(1_024, min(4_096, context_window // 4))
    maximum_output_reserve = max(
        1_024,
        context_window - protocol_reserve - safety_reserve - minimum_input,
    )
    if requested_output_tokens is not None:
        try:
            explicit_output = int(requested_output_tokens)
        except (TypeError, ValueError) as exc:
            raise ValueError("輸出 token 上限必須是整數") from exc
        if explicit_output > maximum_output_reserve:
            raise ValueError(
                f"模型 {model or '(unknown)'} 的 context window {context_window:,} 無法保留 "
                f"{explicit_output:,} 個輸出 tokens 並同時容納必要輸入"
            )
    output_reserve = _bounded_int(
        requested_output_tokens if requested_output_tokens is not None else default_output,
        default_output,
        1_024,
        maximum_output_reserve,
    )
    max_input = context_window - output_reserve - protocol_reserve - safety_reserve
    if max_input < minimum_input:
        raise ValueError(
            f"模型 {model or '(unknown)'} 的 context window {context_window:,} 無法同時保留"
            "輸入、輸出與協定安全空間"
        )
    return TokenBudget(
        model=str(model),
        context_window=context_window,
        reserved_output_tokens=output_reserve,
        protocol_reserve_tokens=protocol_reserve,
        safety_reserve_tokens=safety_reserve,
        max_input_tokens=max_input,
    )
