from __future__ import annotations

from typing import Literal

import httpx
import numpy as np
from pydantic import SecretStr


EmbeddingTask = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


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
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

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
        headers = {"x-goog-api-key": self.api_key.get_secret_value()}
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                for start in range(0, len(texts), self.batch_size):
                    batch = texts[start : start + self.batch_size]
                    response = await client.post(
                        url,
                        headers=headers,
                        json={
                            "requests": [
                                {
                                    "model": f"models/{self.model}",
                                    "content": {"parts": [{"text": text}]},
                                    "taskType": task_type,
                                    "outputDimensionality": self.dimensions,
                                }
                                for text in batch
                            ]
                        },
                    )
                    if response.status_code >= 400:
                        raise EmbeddingProviderError(
                            f"Gemini embedding request failed with status {response.status_code}"
                        )
                    batches.append(self._parse_batch(response, len(batch)))
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError("Gemini embedding request failed") from exc

        return np.concatenate(batches, axis=0)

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
