from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import logging
import math
import random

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


class GeminiProviderError(RuntimeError):
    pass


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
        self.api_key = api_key
        self.model = model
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
        headers = {"x-goog-api-key": self.api_key.get_secret_value()}

        response: httpx.Response | None = None
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            for attempt in range(1, self.max_attempts + 1):
                try:
                    response = await client.post(
                        url,
                        headers=headers,
                        json=payload,
                    )
                except httpx.ReadTimeout:
                    if attempt < self.max_attempts:
                        delay = _compute_backoff_delay(attempt - 1)
                        logger.warning(
                            "Gemini request timed out; retrying (model=%s, attempt=%d/%d, delay=%.2fs)",
                            self.model,
                            attempt,
                            self.max_attempts,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(
                        "Gemini request failed after %d attempts due to ReadTimeout (model=%s)",
                        self.max_attempts,
                        self.model,
                    )
                    raise GeminiProviderError(
                        "The Gemini service timed out while generating a response. "
                        "Please try again in a moment."
                    ) from None

                if response.status_code in RETRYABLE_STATUS_CODES:
                    if attempt < self.max_attempts:
                        delay = _compute_backoff_delay(
                            attempt - 1,
                            response.headers.get("Retry-After"),
                        )
                        logger.warning(
                            "Gemini request returned transient HTTP %d; retrying "
                            "(model=%s, attempt=%d/%d, delay=%.2fs)",
                            response.status_code,
                            self.model,
                            attempt,
                            self.max_attempts,
                            delay,
                        )
                        await asyncio.sleep(delay)
                        continue
                    logger.error(
                        "Gemini request failed after %d attempts with HTTP %d (model=%s)",
                        self.max_attempts,
                        response.status_code,
                        self.model,
                    )
                    raise GeminiProviderError(
                        "The Gemini service is temporarily unavailable. "
                        "Please try again in a moment."
                    )

                if response.status_code >= 400:
                    logger.error(
                        "Gemini request failed with non-retryable HTTP %d (model=%s)",
                        response.status_code,
                        self.model,
                    )
                    raise GeminiProviderError(
                        f"Gemini request failed with status {response.status_code}"
                    )

                break

        assert response is not None
        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiProviderError("Gemini returned no answer candidate")
        parts = candidates[0].get("content", {}).get("parts") or []
        answer = "".join(part.get("text", "") for part in parts).strip()
        if not answer:
            raise GeminiProviderError("Gemini returned an empty answer")
        return answer
