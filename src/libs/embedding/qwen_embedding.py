"""Qwen embedding provider for Alibaba Cloud Bailian (DashScope)."""

from __future__ import annotations

import os
from typing import Any, Optional

from src.libs.embedding.openai_embedding import OpenAIEmbedding


class QwenEmbedding(OpenAIEmbedding):
    """Qwen text embedding via DashScope's OpenAI-compatible endpoint."""

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    API_KEY_ENV = "DASHSCOPE_API_KEY"
    MAX_BATCH_SIZE = 10

    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        resolved_key = (
            api_key
            or getattr(settings.embedding, "api_key", None)
            or os.environ.get(self.API_KEY_ENV)
        )
        if not resolved_key:
            raise ValueError(
                "DashScope API key not provided. Set DASHSCOPE_API_KEY "
                "or pass api_key explicitly."
            )
        super().__init__(
            settings=settings,
            api_key=resolved_key,
            base_url=base_url or self.DEFAULT_BASE_URL,
            **kwargs,
        )

    def embed(
        self,
        texts: list[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> list[list[float]]:
        """Embed texts in DashScope-safe batches of at most 10 inputs."""
        self.validate_texts(texts)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.MAX_BATCH_SIZE):
            batch = texts[start:start + self.MAX_BATCH_SIZE]
            vectors.extend(super().embed(batch, trace=trace, **kwargs))
        return vectors


__all__ = ["QwenEmbedding"]
