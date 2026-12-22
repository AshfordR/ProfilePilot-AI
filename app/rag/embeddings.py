from __future__ import annotations

import asyncio
import logging
from typing import Literal

import httpx
import numpy as np
from pydantic import SecretStr

from app.llm.gemini import (
    RETRYABLE_STATUS_CODES,
    _compute_backoff_delay,
    extract_provider_error,
)

EmbeddingTask = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


class EmbeddingProviderError(RuntimeError):
    pass


class EmbeddingService:
    batch_size = 16

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model: str,
        dimensions: int,
        base_url: str,
        timeout_seconds: float = 30.0,
        max_attempts: int = MAX_ATTEMPTS,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts

    async def embed(
        self,
        texts: list[str],
        *,
        task_type: EmbeddingTask,
    ) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimensions), dtype=np.float32)
        if self.api_key is None:
            raise EmbeddingProviderError("GEMINI_API_KEY is required for embedding requests")

        batches: list[np.ndarray] = []
        url = f"{self.base_url}/models/{self.model}:batchEmbedContents"
        secret_key = self.api_key.get_secret_value()
        headers = {"x-goog-api-key": secret_key}
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                payload = {
                    "requests": [
                        {
                            "model": f"models/{self.model}",
                            "content": {"parts": [{"text": text}]},
                            "taskType": task_type,
                            "outputDimensionality": self.dimensions,
                        }
                        for text in batch
                    ]
                }
                response = await self._post_with_retries(
                    client,
                    url,
                    headers,
                    payload,
                    secret_key,
                )
                batches.append(self._parse_batch(response, len(batch)))

        return np.concatenate(batches, axis=0)

    async def _post_with_retries(
        self,
        client: httpx.AsyncClient,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object],
        secret_key: str,
    ) -> httpx.Response:
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = await client.post(url, headers=headers, json=payload)
            except httpx.TransportError as exc:
                if attempt == self.max_attempts:
                    logger.error(
                        "Gemini embedding request exhausted retries "
                        "(model=%s, attempts=%d, error_type=%s)",
                        self.model,
                        self.max_attempts,
                        type(exc).__name__,
                    )
                    raise EmbeddingProviderError(
                        "Gemini embedding request failed after retries"
                    ) from None
                delay = _compute_backoff_delay(attempt - 1)
                logger.warning(
                    "Gemini embedding transport error; retrying "
                    "(model=%s, attempt=%d/%d, error_type=%s, delay=%.2fs)",
                    self.model,
                    attempt,
                    self.max_attempts,
                    type(exc).__name__,
                    delay,
                )
                await asyncio.sleep(delay)
                continue

            if response.status_code in RETRYABLE_STATUS_CODES:
                provider_status, provider_message = extract_provider_error(
                    response,
                    secret_key,
                )
                detail = ", ".join(
                    value
                    for value in (
                        f"provider_status={provider_status}" if provider_status else "",
                        f"provider_error={provider_message}" if provider_message else "",
                    )
                    if value
                )
                if attempt == self.max_attempts:
                    logger.error(
                        "Gemini embedding request exhausted retries with HTTP %d "
                        "(model=%s, attempts=%d%s)",
                        response.status_code,
                        self.model,
                        self.max_attempts,
                        f", {detail}" if detail else "",
                    )
                    raise EmbeddingProviderError(
                        f"Gemini embedding request failed with status {response.status_code}"
                    )
                delay = _compute_backoff_delay(
                    attempt - 1,
                    response.headers.get("Retry-After"),
                )
                logger.warning(
                    "Gemini embedding request returned transient HTTP %d; retrying "
                    "(model=%s, attempt=%d/%d, delay=%.2fs%s)",
                    response.status_code,
                    self.model,
                    attempt,
                    self.max_attempts,
                    delay,
                    f", {detail}" if detail else "",
                )
                await asyncio.sleep(delay)
                continue

            if response.status_code >= 400:
                provider_status, provider_message = extract_provider_error(
                    response,
                    secret_key,
                )
                detail = ", ".join(
                    value
                    for value in (
                        f"provider_status={provider_status}" if provider_status else "",
                        f"provider_error={provider_message}" if provider_message else "",
                    )
                    if value
                )
                logger.error(
                    "Gemini embedding request failed with HTTP %d "
                    "(model=%s%s)",
                    response.status_code,
                    self.model,
                    f", {detail}" if detail else "",
                )
                raise EmbeddingProviderError(
                    f"Gemini embedding request failed with status {response.status_code}"
                )
            return response

        raise EmbeddingProviderError("Gemini embedding request failed after retries")

    def _parse_batch(self, response: httpx.Response, expected_count: int) -> np.ndarray:
        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingProviderError("Gemini returned invalid embedding data") from exc

        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != expected_count:
            raise EmbeddingProviderError("Gemini returned an unexpected number of embeddings")

        try:
            vectors = np.asarray([item["values"] for item in embeddings], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingProviderError("Gemini returned invalid embedding vectors") from exc
        if vectors.shape != (expected_count, self.dimensions) or not np.isfinite(vectors).all():
            raise EmbeddingProviderError("Gemini returned embeddings with an unexpected shape")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingProviderError("Gemini returned a zero-length embedding")
        return vectors / norms
