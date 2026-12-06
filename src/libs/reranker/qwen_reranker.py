"""DashScope Qwen reranker provider."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

from src.libs.reranker.base_reranker import BaseReranker


class QwenRerankerError(RuntimeError):
    """Raised when the DashScope rerank request fails or is malformed."""


class QwenReranker(BaseReranker):
    """Rerank candidates with DashScope's Qwen rerank API."""

    DEFAULT_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank"

    def __init__(
        self,
        settings: Any,
        api_key: Optional[str] = None,
        endpoint: Optional[str] = None,
        timeout: float = 60.0,
        **kwargs: Any,
    ) -> None:
        self.settings = settings
        self.model = settings.rerank.model
        self.api_key = (
            api_key
            or getattr(settings.rerank, "api_key", None)
            or getattr(settings.llm, "api_key", None)
            or os.environ.get("DASHSCOPE_API_KEY")
        )
        if not self.api_key:
            raise ValueError(
                "DashScope API key not provided. Set DASHSCOPE_API_KEY "
                "or pass api_key explicitly."
            )
        self.endpoint = endpoint or getattr(settings.rerank, "endpoint", None) or self.DEFAULT_URL
        self.timeout = timeout
        self.kwargs = kwargs

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        self.validate_query(query)
        self.validate_candidates(candidates)

        documents = [
            str(candidate.get("text", candidate.get("content", "")))
            for candidate in candidates
        ]
        payload = {
            "model": kwargs.get("model", self.model),
            "input": {"query": query, "documents": documents},
            "parameters": {
                "top_n": kwargs.get("top_n", len(documents)),
                "return_documents": False,
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(timeout=kwargs.get("timeout", self.timeout)) as client:
                response = client.post(self.endpoint, json=payload, headers=headers)
            if response.status_code != 200:
                raise QwenRerankerError(
                    f"DashScope rerank API error (HTTP {response.status_code}): "
                    f"{self._error_detail(response)}"
                )
            data = response.json()
        except httpx.TimeoutException as exc:
            raise QwenRerankerError("DashScope rerank request timed out") from exc
        except httpx.RequestError as exc:
            raise QwenRerankerError(f"DashScope rerank connection failed: {exc}") from exc

        results = data.get("output", {}).get("results", [])
        if not isinstance(results, list):
            raise QwenRerankerError("DashScope rerank response has invalid output.results")

        reranked: List[Dict[str, Any]] = []
        for item in results:
            index = item.get("index")
            if not isinstance(index, int) or not 0 <= index < len(candidates):
                continue
            candidate = candidates[index].copy()
            score = item.get("relevance_score", item.get("score", 0.0))
            candidate["rerank_score"] = float(score)
            reranked.append(candidate)
        if not reranked:
            raise QwenRerankerError("DashScope rerank response returned no valid results")
        return reranked

    @staticmethod
    def _error_detail(response: httpx.Response) -> str:
        try:
            body = response.json()
            return str(body.get("message") or body.get("error") or body)
        except ValueError:
            return response.text[:500]


__all__ = ["QwenReranker", "QwenRerankerError"]
