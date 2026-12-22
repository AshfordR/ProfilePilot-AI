import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import logging

import httpx
import pytest
from pydantic import SecretStr

from app.llm.gemini import GeminiProvider, GeminiProviderError


def make_provider(*, timeout_seconds: float = 60.0) -> GeminiProvider:
    return GeminiProvider(
        api_key=SecretStr("super-secret-api-key"),
        model="gemini-flash-latest",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds=timeout_seconds,
    )


def make_success_response(text: str = "Ashford built RAG pipelines.") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": text}],
                    }
                }
            ]
        },
    )


class ScriptedAsyncClient:
    outcomes: list = []
    calls: list[dict] = []
    timeouts: list[float] = []

    def __init__(self, timeout):
        self.timeouts.append(timeout)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def post(self, url, *, headers, json):
        self.calls.append({"url": url, "headers": headers, "json": json})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def configure_client(monkeypatch, outcomes):
    ScriptedAsyncClient.outcomes = list(outcomes)
    ScriptedAsyncClient.calls = []
    ScriptedAsyncClient.timeouts = []
    monkeypatch.setattr("app.llm.gemini.httpx.AsyncClient", ScriptedAsyncClient)


def record_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("app.llm.gemini.asyncio.sleep", fake_sleep)
    return sleeps


def test_gemini_generate_success_preserves_request_and_timeout(monkeypatch):
    configure_client(monkeypatch, [make_success_response("Hello from Ashford's assistant.")])
    sleeps = record_sleeps(monkeypatch)
    provider = make_provider()

    answer = asyncio.run(provider.generate("system guidance", "user question"))

    assert answer == "Hello from Ashford's assistant."
    assert sleeps == []
    assert ScriptedAsyncClient.timeouts == [60.0]
    assert len(ScriptedAsyncClient.calls) == 1
    call = ScriptedAsyncClient.calls[0]
    assert call["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-flash-latest:generateContent"
    )
    assert call["headers"] == {"x-goog-api-key": "super-secret-api-key"}
    assert call["json"] == {
        "systemInstruction": {"parts": [{"text": "system guidance"}]},
        "contents": [{"role": "user", "parts": [{"text": "user question"}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
    }


def test_gemini_retries_503_and_succeeds_with_backoff_jitter(monkeypatch, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.Response(503),
            httpx.Response(503),
            make_success_response("Recovered response."),
        ],
    )
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    answer = asyncio.run(
        make_provider().generate("private system prompt", "personal user prompt")
    )

    assert answer == "Recovered response."
    assert len(ScriptedAsyncClient.calls) == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0
    assert 3.0 <= sleeps[1] <= 5.0
    log_text = caplog.text
    assert "503" in log_text
    assert "super-secret-api-key" not in log_text
    assert "private system prompt" not in log_text
    assert "personal user prompt" not in log_text


def test_gemini_exhausts_retries_on_503_and_raises_friendly_error(monkeypatch, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(503),
        ],
    )
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    with pytest.raises(GeminiProviderError, match="temporarily unavailable") as exc_info:
        asyncio.run(make_provider().generate("sys secret", "user secret"))

    assert isinstance(exc_info.value, RuntimeError)
    assert len(ScriptedAsyncClient.calls) == 3
    assert len(sleeps) == 2
    assert "super-secret-api-key" not in caplog.text
    assert "sys secret" not in caplog.text
    assert "user secret" not in caplog.text


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504])
def test_gemini_retries_all_transient_status_codes(monkeypatch, status_code):
    configure_client(
        monkeypatch,
        [
            httpx.Response(status_code),
            make_success_response("OK"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)

    answer = asyncio.run(make_provider().generate("sys", "user"))

    assert answer == "OK"
    assert len(ScriptedAsyncClient.calls) == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0


def test_gemini_respects_numeric_retry_after_header(monkeypatch):
    configure_client(
        monkeypatch,
        [
            httpx.Response(429, headers={"Retry-After": "4"}),
            make_success_response("After wait"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)

    answer = asyncio.run(make_provider().generate("sys", "user"))

    assert answer == "After wait"
    assert sleeps == [4.0]


def test_gemini_respects_http_date_retry_after_header(monkeypatch):
    future = datetime.now(timezone.utc) + timedelta(seconds=6)
    configure_client(
        monkeypatch,
        [
            httpx.Response(503, headers={"Retry-After": format_datetime(future, usegmt=True)}),
            make_success_response("After date wait"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)

    answer = asyncio.run(make_provider().generate("sys", "user"))

    assert answer == "After date wait"
    assert len(sleeps) == 1
    assert 3.0 <= sleeps[0] <= 7.0


def test_gemini_retries_read_timeout_and_succeeds(monkeypatch):
    configure_client(
        monkeypatch,
        [
            httpx.ReadTimeout("timed out"),
            make_success_response("Succeeded after timeout"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)

    answer = asyncio.run(make_provider().generate("sys", "user"))

    assert answer == "Succeeded after timeout"
    assert len(ScriptedAsyncClient.calls) == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0


def test_gemini_exhausts_retries_on_read_timeout(monkeypatch, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.ReadTimeout("timed out 1"),
            httpx.ReadTimeout("timed out 2"),
            httpx.ReadTimeout("timed out 3"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    with pytest.raises(GeminiProviderError, match="timed out") as exc_info:
        asyncio.run(make_provider().generate("sys prompt", "private question"))

    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True
    assert len(ScriptedAsyncClient.calls) == 3
    assert len(sleeps) == 2
    assert "super-secret-api-key" not in caplog.text
    assert "private question" not in caplog.text


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_gemini_does_not_retry_permanent_errors(monkeypatch, status_code, caplog):
    configure_client(monkeypatch, [httpx.Response(status_code)])
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    with pytest.raises(GeminiProviderError, match=f"status {status_code}"):
        asyncio.run(make_provider().generate("sys prompt", "private question"))

    assert len(ScriptedAsyncClient.calls) == 1
    assert sleeps == []
    assert "super-secret-api-key" not in caplog.text
    assert "private question" not in caplog.text


def test_gemini_rejects_empty_candidates_and_empty_text(monkeypatch):
    configure_client(monkeypatch, [httpx.Response(200, json={"candidates": []})])
    with pytest.raises(GeminiProviderError, match="no answer candidate"):
        asyncio.run(make_provider().generate("sys", "user"))

    configure_client(monkeypatch, [make_success_response("   ")])
    with pytest.raises(GeminiProviderError, match="empty answer"):
        asyncio.run(make_provider().generate("sys", "user"))
