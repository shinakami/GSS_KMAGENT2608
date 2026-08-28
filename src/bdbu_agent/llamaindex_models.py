"""LlamaIndex adapters for the project's existing OpenAI-compatible services.

These adapters deliberately do not replace the application's model client.
They provide one shared integration seam for retrieval experiments without
creating a second embedding cache or a second set of endpoint settings.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from pydantic import PrivateAttr

from llama_index.core.embeddings import BaseEmbedding
from llama_index.llms.openai_like import OpenAILike


class BDBUEmbeddingAdapter(BaseEmbedding):
    """Expose the existing cached ``EmbeddingService`` to LlamaIndex."""

    _service: Any = PrivateAttr()

    def __init__(self, service: Any):
        super().__init__(
            model_name=str(service.model),
            embed_batch_size=max(1, int(service.batch_size)),
        )
        self._service = service

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._service.embed_many([query])[0][0]

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._service.embed_many([text])[0][0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._service.embed_many(list(texts))[0]


def build_openai_like_llm(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    context_window: int | None = None,
) -> OpenAILike:
    """Build a no-call-yet LlamaIndex LLM wrapper from BDBU settings.

    Retrieval does not call this adapter.  It exists for future LlamaIndex
    components while keeping the current generation and Agent paths stable.
    """

    resolved_model = str(model or os.getenv("LOCAL_LLM_MODEL", "")).strip()
    resolved_base = str(base_url or os.getenv("LOCAL_LLM_BASE_URL", "")).strip().rstrip("/")
    resolved_key = str(api_key or os.getenv("LOCAL_LLM_API_KEY", "")).strip()
    if not resolved_model or not resolved_base:
        raise ValueError("LOCAL_LLM_MODEL and LOCAL_LLM_BASE_URL are required")
    return OpenAILike(
        model=resolved_model,
        api_base=resolved_base,
        api_key=resolved_key or "local-no-key",
        is_chat_model=True,
        is_function_calling_model=False,
        context_window=int(context_window or os.getenv("LOCAL_LLM_CONTEXT_TOKENS", "65536")),
        max_tokens=None,
        timeout=float(timeout or os.getenv("LOCAL_LLM_TIMEOUT", "1800")),
        max_retries=0,
    )
