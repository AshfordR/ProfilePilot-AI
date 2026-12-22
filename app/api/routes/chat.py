from fastapi import APIRouter, HTTPException, Request, status
import logging

from app.schemas.chat import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
async def chat(payload: ChatRequest, request: Request) -> ChatResponse:
    chat_service = getattr(request.app.state, "chat_service", None)
    if chat_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chat is not configured",
        )
    try:
        return await chat_service.answer(payload.question, payload.conversation_id)
    except RuntimeError as exc:
        logger.exception("Gemini-backed chat request failed")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The configured Gemini services could not process the request",
        ) from exc
