"""Direct Gemini generation diagnostic script (bypasses RAG and FAISS).

Usage:
    python scripts/gemini_check.py
    python scripts/gemini_check.py --model gemini-flash-lite-latest
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import httpx

from app.core.config import get_settings
from app.llm.gemini import extract_provider_error, sanitize_error_text


def _normalize_model(model: str) -> str:
    cleaned = model.strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :].strip()
    return cleaned


async def run_diagnostic(
    *,
    model: str | None = None,
    timeout_seconds: float = 30.0,
) -> tuple[dict[str, object], int]:
    settings = get_settings()
    selected_model = _normalize_model(model or settings.gemini_model)
    result: dict[str, object] = {
        "configured": bool(settings.gemini_api_key),
        "model": selected_model,
        "embedding_model": settings.gemini_embedding_model,
    }
    if not settings.gemini_api_key:
        result["ok"] = False
        result["error"] = "GEMINI_API_KEY is not configured"
        return result, 1

    secret_key = settings.gemini_api_key.get_secret_value()
    base_url = settings.gemini_api_base_url.rstrip("/")
    headers = {"x-goog-api-key": secret_key}

    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        meta_start = time.perf_counter()
        try:
            meta_response = await client.get(
                f"{base_url}/models/{selected_model}",
                headers=headers,
            )
            result["metadata_duration_ms"] = round((time.perf_counter() - meta_start) * 1000)
            result["metadata_status"] = meta_response.status_code
            if meta_response.status_code == 200:
                meta = meta_response.json()
                methods = meta.get("supportedGenerationMethods") or []
                result["supports_generate_content"] = "generateContent" in methods
            else:
                result["supports_generate_content"] = False
                err_status, err_msg = extract_provider_error(meta_response, secret_key)
                if err_status:
                    result["metadata_error_status"] = err_status
                if err_msg:
                    result["metadata_error"] = err_msg
        except httpx.HTTPError as exc:
            result["metadata_duration_ms"] = round((time.perf_counter() - meta_start) * 1000)
            result["supports_generate_content"] = False
            result["metadata_error"] = sanitize_error_text(type(exc).__name__, secret_key)

        gen_start = time.perf_counter()
        try:
            response = await client.post(
                f"{base_url}/models/{selected_model}:generateContent",
                headers=headers,
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{"text": "Reply only: ok"}],
                        }
                    ],
                    "generationConfig": {"maxOutputTokens": 16},
                },
            )
            result["generate_duration_ms"] = round((time.perf_counter() - gen_start) * 1000)
            result["generate_status"] = response.status_code
            if response.status_code == 200:
                data = response.json()
                candidates = data.get("candidates") or []
                result["model_version"] = data.get("modelVersion")
                if candidates:
                    result["finish_reason"] = candidates[0].get("finishReason")
                    parts = candidates[0].get("content", {}).get("parts") or []
                    text = "".join(part.get("text", "") for part in parts).strip()
                    result["has_text"] = bool(text)
                else:
                    result["has_text"] = False
                result["ok"] = bool(result.get("has_text"))
            else:
                err_status, err_msg = extract_provider_error(response, secret_key)
                if err_status:
                    result["generate_error_status"] = err_status
                if err_msg:
                    result["generate_error"] = err_msg
                result["ok"] = False
        except httpx.HTTPError as exc:
            result["generate_duration_ms"] = round((time.perf_counter() - gen_start) * 1000)
            result["generate_error"] = sanitize_error_text(type(exc).__name__, secret_key)
            result["ok"] = False

    return result, 0 if result["ok"] else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Gemini model metadata and run a minimal direct generateContent check."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Gemini model ID to test (defaults to GEMINI_MODEL).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Request timeout in seconds (default: 30).",
    )
    args = parser.parse_args()
    result, exit_code = asyncio.run(
        run_diagnostic(model=args.model, timeout_seconds=args.timeout)
    )
    print(json.dumps(result, indent=2))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
