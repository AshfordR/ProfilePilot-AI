from fastapi import APIRouter, Depends, HTTPException, status

from app.core.security import require_admin

router = APIRouter(prefix="/api", tags=["knowledge ingestion"])


@router.post("/ingest", dependencies=[Depends(require_admin)])
def ingest() -> None:
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Knowledge ingestion is not available until the RAG pipeline is initialized",
    )
