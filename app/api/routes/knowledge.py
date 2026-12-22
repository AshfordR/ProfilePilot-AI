from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class KnowledgeStatus(BaseModel):
    status: Literal["not_ready"] = "not_ready"
    documents: int = 0
    chunks: int = 0


@router.get("/status", response_model=KnowledgeStatus)
def knowledge_status() -> KnowledgeStatus:
    return KnowledgeStatus()
