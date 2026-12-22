import asyncio

import httpx

from app.core.config import get_settings


async def main() -> None:
    settings = get_settings()
    if not settings.gemini_api_key:
        print({"configured": False})
        return

    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            f"{settings.gemini_api_base_url}/models/{settings.gemini_model}:generateContent",
            headers={"x-goog-api-key": settings.gemini_api_key.get_secret_value()},
            json={
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": "Reply only: ok"}],
                    }
                ],
                "generationConfig": {"maxOutputTokens": 5},
            },
        )
    print({"configured": True, "status": response.status_code})


asyncio.run(main())
