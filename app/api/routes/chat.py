from fastapi import APIRouter, HTTPException, Request, status

from app.schemas.chat import ChatRequest

router = APIRouter(prefix="/api", tags=["chat"])


@router.post("/chat")
def chat(_: ChatRequest) -> None:
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Grounded chat is not available until RAG is initialized",
    )
