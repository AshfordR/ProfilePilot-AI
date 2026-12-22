from __future__ import annotations

import httpx
from pydantic import SecretStr


class GeminiProvider:
    def __init__(
        self,
        api_key: SecretStr,
        model: str,
        base_url: str,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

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
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            response = await client.post(
                url,
                headers={"x-goog-api-key": self.api_key.get_secret_value()},
                json=payload,
            )

        if response.status_code >= 400:
            raise RuntimeError(
                f"Gemini request failed with status {response.status_code}"
            )

        data = response.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no answer candidate")
        parts = candidates[0].get("content", {}).get("parts") or []
        answer = "".join(part.get("text", "") for part in parts).strip()
        if not answer:
            raise RuntimeError("Gemini returned an empty answer")
        return answer
