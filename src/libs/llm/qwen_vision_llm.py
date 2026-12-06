"""Qwen vision LLM provider for Alibaba Cloud Bailian (DashScope)."""

from __future__ import annotations

import os
from typing import Any, Optional

from src.libs.llm.openai_vision_llm import OpenAIVisionLLM


class QwenVisionLLM(OpenAIVisionLLM):
    """Qwen-VL model via DashScope's OpenAI-compatible endpoint."""

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    API_KEY_ENV = "DASHSCOPE_API_KEY"

    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        vision_settings = getattr(settings, "vision_llm", None)
        resolved_key = (
            api_key
            or (getattr(vision_settings, "api_key", None) if vision_settings else None)
            or getattr(settings.llm, "api_key", None)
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


__all__ = ["QwenVisionLLM"]
