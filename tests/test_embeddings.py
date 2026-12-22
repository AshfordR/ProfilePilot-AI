import asyncio

import httpx
import numpy as np
import pytest
from pydantic import SecretStr

from app.rag.embeddings import EmbeddingProviderError, EmbeddingService


class FakeAsyncClient:
    calls = []
    status_code = 200

    def __init__(self, timeout):
        self.timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, url, *, headers, json):
        self.calls.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(
            self.status_code,
            json={
                "embeddings": [
                    {"values": [3.0, 4.0]} for _ in json["requests"]
                ]
            },
        )


def make_service() -> EmbeddingService:
    return EmbeddingService(
        api_key=SecretStr("test-api-key"),
        model="gemini-embedding-001",
        dimensions=2,
        base_url="https://generativelanguage.googleapis.com/v1beta",
    )


def test_gemini_embeddings_are_batched_and_normalized(monkeypatch):
    FakeAsyncClient.calls = []
    FakeAsyncClient.status_code = 200
    monkeypatch.setattr("app.rag.embeddings.httpx.AsyncClient", FakeAsyncClient)

    vectors = asyncio.run(make_service().embed(["knowledge"] * 17, task_type="RETRIEVAL_DOCUMENT"))

    assert vectors.shape == (17, 2)
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert len(FakeAsyncClient.calls) == 2
    first_request = FakeAsyncClient.calls[0]["json"]["requests"][0]
    assert FakeAsyncClient.calls[0]["url"].endswith(":batchEmbedContents")
    assert first_request["taskType"] == "RETRIEVAL_DOCUMENT"
    assert first_request["outputDimensionality"] == 2


def test_gemini_embedding_provider_errors_are_explicit(monkeypatch):
    FakeAsyncClient.calls = []
    FakeAsyncClient.status_code = 429
    monkeypatch.setattr("app.rag.embeddings.httpx.AsyncClient", FakeAsyncClient)

    with pytest.raises(EmbeddingProviderError, match="status 429"):
        asyncio.run(make_service().embed(["question"], task_type="RETRIEVAL_QUERY"))


def test_empty_embedding_input_needs_no_api_key():
    service = EmbeddingService(
        api_key=None,
        model="gemini-embedding-001",
        dimensions=768,
        base_url="https://generativelanguage.googleapis.com/v1beta",
    )

    vectors = asyncio.run(service.embed([], task_type="RETRIEVAL_QUERY"))

    assert vectors.shape == (0, 768)
