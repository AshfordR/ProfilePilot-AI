from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


class KnowledgeStatus(BaseModel):
    status: Literal["ready", "not_ready"]
    documents: int
    chunks: int


@router.get("/status", response_model=KnowledgeStatus)
def knowledge_status(request: Request) -> KnowledgeStatus:
    pipeline = getattr(request.app.state, "rag_pipeline", None)
    if pipeline is None:
        return KnowledgeStatus(status="not_ready", documents=0, chunks=0)
    status_values = pipeline.store.status
    return KnowledgeStatus(
        status=status_values["status"],
        documents=int(status_values["documents"]),
        chunks=int(status_values["chunks"]),
    )
