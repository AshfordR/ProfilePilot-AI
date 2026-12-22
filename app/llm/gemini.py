from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import random
import re
import time

import httpx
from pydantic import SecretStr

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_BACKOFF_RANGES: tuple[tuple[float, float], ...] = (
    (1.0, 2.0),
    (3.0, 5.0),
)
MAX_RETRY_AFTER_SECONDS = 30.0
MAX_ERROR_DETAIL_CHARS = 200
_GOOGLE_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{10,}")
_KEY_PARAM_PATTERN = re.compile(r"(?i)(key=)[^&\s\"']+")
_EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


class GeminiProviderError(RuntimeError):
    pass


def sanitize_error_text(text: str, api_key: str | None = None) -> str:
    cleaned = " ".join(text.split())
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = _GOOGLE_API_KEY_PATTERN.sub("[REDACTED]", cleaned)
    cleaned = _KEY_PARAM_PATTERN.sub(r"\1[REDACTED]", cleaned)
    cleaned = _EMAIL_PATTERN.sub("[REDACTED_EMAIL]", cleaned)
    if len(cleaned) > MAX_ERROR_DETAIL_CHARS:
        return f"{cleaned[:MAX_ERROR_DETAIL_CHARS - 3]}..."
    return cleaned


def extract_provider_error(
    response: httpx.Response,
    api_key: str | None = None,
) -> tuple[str | None, str | None]:
    try:
        payload = response.json()
    except ValueError:
        return None, None
    if not isinstance(payload, dict):
        return None, None
    error = payload.get("error")
    if not isinstance(error, dict):
        return None, None
    raw_status = error.get("status")
    raw_message = error.get("message")
    provider_status = (
        sanitize_error_text(str(raw_status), api_key) if raw_status is not None else None
    )
    provider_message = (
        sanitize_error_text(str(raw_message), api_key) if raw_message is not None else None
    )
    return provider_status, provider_message


def _parse_retry_after(
    header_value: str | None,
    max_delay: float = MAX_RETRY_AFTER_SECONDS,
) -> float | None:
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if not math.isfinite(seconds):
            return None
        return min(max(0.0, seconds), max_delay)
    except ValueError:
        pass
    try:
        retry_at = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    seconds = (retry_at - datetime.now(timezone.utc)).total_seconds()
    return min(max(0.0, seconds), max_delay)


def _compute_backoff_delay(
    retry_index: int,
    retry_after_header: str | None = None,
) -> float:
    retry_after = _parse_retry_after(retry_after_header)
    if retry_after is not None:
        return retry_after
    low, high = DEFAULT_BACKOFF_RANGES[
        min(retry_index, len(DEFAULT_BACKOFF_RANGES) - 1)
    ]
    return random.uniform(low, high)


def _format_provider_detail(
    provider_status: str | None,
    provider_message: str | None,
) -> str:
    parts: list[str] = []
    if provider_status:
        parts.append(f"provider_status={provider_status}")
    if provider_message:
        parts.append(f"provider_error={provider_message}")
    return f", {', '.join(parts)}" if parts else ""


class GeminiProvider:
    def __init__(
        self,
        api_key: SecretStr,
        model: str,
        base_url: str,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        normalized_model = model.strip()
        if normalized_model.startswith("models/"):
            normalized_model = normalized_model[len("models/") :].strip()
        if not normalized_model or "/" in normalized_model:
            raise ValueError("model must be a valid Gemini model ID")
        self.api_key = api_key
        self.model = normalized_model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        url = f"{self.base_url}/models/{self.model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 700,
            },
        }
        secret_key = self.api_key.get_secret_value()
        headers = {"x-goog-api-key": secret_key}

        response: httpx.Response | None = None
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for attempt in range(1, self.max_attempts + 1):
                attempt_started = time.perf_counter()
                try:
                    response = await client.post(
                        url,
                        headers=headers,
                        json=payload,
                    )
                except httpx.ReadTimeout:
                    duration_ms = (time.perf_counter() - attempt_started) * 1000
                    if attempt < self.max_attempts:
                        delay = _compute_backoff_delay(attempt - 1)
                        logger.warning(
                            "Gemini request timed out; retrying "
                            "(model=%s, attempt=%d/%d, duration_ms=%.0f, delay=%.2fs)",
                            self.model,
                            attempt,
                            self.max_attempts,
                            duration_ms,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(
                        "Gemini request failed after %d attempts due to ReadTimeout "
                        "(model=%s, duration_ms=%.0f)",
                        self.max_attempts,
                        self.model,
                        duration_ms,
                    )
                    raise GeminiProviderError(
                        "The Gemini service timed out while generating a response. "
                        "Please try again in a moment."
                    ) from None

                duration_ms = (time.perf_counter() - attempt_started) * 1000

                if response.status_code in RETRYABLE_STATUS_CODES:
                    provider_status, provider_message = extract_provider_error(
                        response, secret_key
                    )
                    detail = _format_provider_detail(provider_status, provider_message)
                    if attempt < self.max_attempts:
                        delay = _compute_backoff_delay(
                            attempt - 1,
                            response.headers.get("Retry-After"),
                        )
                        logger.warning(
                            "Gemini request returned transient HTTP %d; retrying "
                            "(model=%s, attempt=%d/%d, duration_ms=%.0f, delay=%.2fs%s)",
                            response.status_code,
                            self.model,
                            attempt,
                            self.max_attempts,
                            duration_ms,
                            delay,
                            detail,
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(
                        "Gemini request failed after %d attempts with HTTP %d "
                        "(model=%s, duration_ms=%.0f%s)",
                        self.max_attempts,
                        response.status_code,
                        self.model,
                        duration_ms,
                        detail,
                    )
                    raise GeminiProviderError(
                        "The Gemini service is temporarily unavailable. "
                        "Please try again in a moment."
                    )

                if response.status_code >= 400:
                    provider_status, provider_message = extract_provider_error(
                        response, secret_key
                    )
                    detail = _format_provider_detail(provider_status, provider_message)
                    logger.error(
                        "Gemini request failed with non-retryable HTTP %d "
                        "(model=%s, attempt=%d/%d, duration_ms=%.0f%s)",
                        response.status_code,
                        self.model,
                        attempt,
                        self.max_attempts,
                        duration_ms,
                        detail,
                    )
                    raise GeminiProviderError(
                        f"Gemini request failed with status {response.status_code}"
                    )

                data = response.json()
                model_version = data.get("modelVersion")
                logger.info(
                    "Gemini request succeeded "
                    "(model=%s, model_version=%s, status=%d, attempt=%d/%d, duration_ms=%.0f)",
                    self.model,
                    model_version or "unknown",
                    response.status_code,
                    attempt,
                    self.max_attempts,
                    duration_ms,
                )
                break

        assert response is not None
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiProviderError("Gemini returned no answer candidate")
        parts = candidates[0].get("content", {}).get("parts") or []
        answer = "".join(part.get("text", "") for part in parts).strip()
        if not answer:
            raise GeminiProviderError("Gemini returned an empty answer")
        return answer
