import asyncio
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
import logging

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.core.config import Settings
from app.llm.gemini import (
    GeminiProvider,
    GeminiProviderError,
    extract_provider_error,
    sanitize_error_text,
)
from scripts import gemini_check


def make_provider(*, model: str = "gemini-flash-latest", timeout_seconds: float = 60.0) -> GeminiProvider:
    return GeminiProvider(
        api_key=SecretStr("super-secret-api-key"),
        model=model,
        base_url="https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds=timeout_seconds,
    )


def make_success_response(
    text: str = "Ashford built RAG pipelines.",
    *,
    model_version: str = "gemini-flash-test-version",
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "modelVersion": model_version,
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [{"text": text}],
                    },
                }
            ],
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

    async def get(self, url, *, headers):
        self.calls.append({"method": "GET", "url": url, "headers": headers})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def post(self, url, *, headers, json):
        self.calls.append({"method": "POST", "url": url, "headers": headers, "json": json})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def configure_client(monkeypatch, outcomes, module="app.llm.gemini"):
    ScriptedAsyncClient.outcomes = list(outcomes)
    ScriptedAsyncClient.calls = []
    ScriptedAsyncClient.timeouts = []
    monkeypatch.setattr(f"{module}.httpx.AsyncClient", ScriptedAsyncClient)


def record_sleeps(monkeypatch) -> list[float]:
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("app.llm.gemini.asyncio.sleep", fake_sleep)
    return sleeps


def test_gemini_generate_success_preserves_request_and_timeout(monkeypatch, caplog):
    configure_client(monkeypatch, [make_success_response("Hello from Ashford's assistant.")])
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.INFO, logger="app.llm.gemini")
    provider = make_provider(model="models/gemini-3.5-flash-lite")

    answer = asyncio.run(provider.generate("system guidance", "user question"))

    assert answer == "Hello from Ashford's assistant."
    assert sleeps == []
    assert ScriptedAsyncClient.timeouts == [60.0]
    assert len(ScriptedAsyncClient.calls) == 1
    call = ScriptedAsyncClient.calls[0]
    assert call["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-3.5-flash-lite:generateContent"
    )
    assert call["headers"] == {"x-goog-api-key": "super-secret-api-key"}
    assert call["json"] == {
        "systemInstruction": {"parts": [{"text": "system guidance"}]},
        "contents": [{"role": "user", "parts": [{"text": "user question"}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700},
    }
    assert "duration_ms=" in caplog.text
    assert "model_version=gemini-flash-test-version" in caplog.text
    assert "super-secret-api-key" not in caplog.text
    assert "user question" not in caplog.text


def test_gemini_retries_503_and_succeeds_with_backoff_jitter(monkeypatch, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.Response(
                503,
                json={
                    "error": {
                        "status": "UNAVAILABLE",
                        "message": "High demand for key=super-secret-api-key user@example.com",
                    }
                },
            ),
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
    assert "duration_ms=" in log_text
    assert "provider_status=UNAVAILABLE" in log_text
    assert "High demand" in log_text
    assert "super-secret-api-key" not in log_text
    assert "user@example.com" not in log_text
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
    assert "duration_ms=" in caplog.text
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


def test_gemini_retries_read_timeout_and_succeeds(monkeypatch, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.ReadTimeout("timed out"),
            make_success_response("Succeeded after timeout"),
        ],
    )
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    answer = asyncio.run(make_provider().generate("sys", "user"))

    assert answer == "Succeeded after timeout"
    assert len(ScriptedAsyncClient.calls) == 2
    assert len(sleeps) == 1
    assert 1.0 <= sleeps[0] <= 2.0
    assert "duration_ms=" in caplog.text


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
    assert "duration_ms=" in caplog.text
    assert "super-secret-api-key" not in caplog.text
    assert "private question" not in caplog.text


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_gemini_does_not_retry_permanent_errors(monkeypatch, status_code, caplog):
    configure_client(
        monkeypatch,
        [
            httpx.Response(
                status_code,
                json={"error": {"status": "INVALID_ARGUMENT", "message": "Bad request AIzaSyFakeKey123456"}},
            )
        ],
    )
    sleeps = record_sleeps(monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.llm.gemini")

    with pytest.raises(GeminiProviderError, match=f"status {status_code}"):
        asyncio.run(make_provider().generate("sys prompt", "private question"))

    assert len(ScriptedAsyncClient.calls) == 1
    assert sleeps == []
    assert "provider_status=INVALID_ARGUMENT" in caplog.text
    assert "duration_ms=" in caplog.text
    assert "AIzaSyFakeKey123456" not in caplog.text
    assert "super-secret-api-key" not in caplog.text
    assert "private question" not in caplog.text


def test_gemini_rejects_empty_candidates_and_empty_text(monkeypatch):
    configure_client(monkeypatch, [httpx.Response(200, json={"candidates": []})])
    with pytest.raises(GeminiProviderError, match="no answer candidate"):
        asyncio.run(make_provider().generate("sys", "user"))

    configure_client(monkeypatch, [make_success_response("   ")])
    with pytest.raises(GeminiProviderError, match="empty answer"):
        asyncio.run(make_provider().generate("sys", "user"))


def test_sanitize_and_extract_provider_error_redacts_secrets_and_pii():
    raw = "API key AIzaSySecretValue99999 and foo@bar.com ?key=other-secret"
    sanitized = sanitize_error_text(raw, api_key="explicit-secret")
    assert "AIzaSySecretValue99999" not in sanitized
    assert "foo@bar.com" not in sanitized
    assert "other-secret" not in sanitized
    assert "[REDACTED]" in sanitized
    assert "[REDACTED_EMAIL]" in sanitized

    resp = httpx.Response(503, text="<html>not json</html>")
    assert extract_provider_error(resp) == (None, None)


def test_gemini_model_setting_is_separate_and_normalized():
    settings = Settings(
        _env_file=None,
        gemini_model="  models/gemini-3.5-flash-lite  ",
        gemini_embedding_model="gemini-embedding-001",
    )
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.gemini_embedding_model == "gemini-embedding-001"

    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_model="   ")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_model="bad/model/id")


def test_gemini_diagnostic_script_checks_metadata_and_minimal_prompt(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("super-secret-api-key"),
        gemini_model="gemini-flash-latest",
        gemini_embedding_model="gemini-embedding-001",
    )
    monkeypatch.setattr(gemini_check, "get_settings", lambda: settings)
    configure_client(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={"supportedGenerationMethods": ["generateContent", "countTokens"]},
            ),
            make_success_response("ok", model_version="gemini-3.5-flash-lite"),
        ],
        module="scripts.gemini_check",
    )

    result, exit_code = asyncio.run(gemini_check.run_diagnostic(model="models/gemini-3.5-flash-lite"))

    assert exit_code == 0
    assert result["ok"] is True
    assert result["model"] == "gemini-3.5-flash-lite"
    assert result["embedding_model"] == "gemini-embedding-001"
    assert result["supports_generate_content"] is True
    assert result["generate_status"] == 200
    assert result["model_version"] == "gemini-3.5-flash-lite"
    assert ScriptedAsyncClient.calls[0]["method"] == "GET"
    assert ScriptedAsyncClient.calls[0]["url"].endswith("/models/gemini-3.5-flash-lite")
    assert ScriptedAsyncClient.calls[1]["method"] == "POST"
    assert ScriptedAsyncClient.calls[1]["url"].endswith("/models/gemini-3.5-flash-lite:generateContent")
    assert "super-secret-api-key" not in str(result)


def test_gemini_diagnostic_script_reports_sanitized_failure(monkeypatch):
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("super-secret-api-key"),
        gemini_model="gemini-flash-latest",
        gemini_embedding_model="gemini-embedding-001",
    )
    monkeypatch.setattr(gemini_check, "get_settings", lambda: settings)
    configure_client(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={"supportedGenerationMethods": ["generateContent"]},
            ),
            httpx.Response(
                503,
                json={
                    "error": {
                        "status": "UNAVAILABLE",
                        "message": "Model overloaded key=super-secret-api-key",
                    }
                },
            ),
        ],
        module="scripts.gemini_check",
    )

    result, exit_code = asyncio.run(gemini_check.run_diagnostic())

    assert exit_code == 1
    assert result["ok"] is False
    assert result["generate_status"] == 503
    assert result["generate_error_status"] == "UNAVAILABLE"
    assert "super-secret-api-key" not in str(result)
