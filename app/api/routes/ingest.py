from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Request, status

from app.core.security import require_admin
from app.rag.embeddings import EmbeddingProviderError

router = APIRouter(prefix="/api", tags=["knowledge ingestion"])


@router.post("/ingest", dependencies=[Depends(require_admin)])
async def ingest(
    request: Request,
    file: UploadFile = File(...),
) -> dict[str, int | str]:
    settings = request.app.state.settings
    if not file.filename:
        raise HTTPException(status_code=422, detail="A PDF or Markdown filename is required")

    filename = Path(file.filename).name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".md", ".markdown"}:
        raise HTTPException(status_code=422, detail="Only PDF and Markdown documents are supported")

    data = await file.read(settings.max_ingest_bytes + 1)
    if len(data) > settings.max_ingest_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Document exceeds the {settings.max_ingest_bytes}-byte upload limit",
        )

    pipeline = request.app.state.rag_pipeline
    try:
        return await pipeline.ingest_upload(filename, data)
    except EmbeddingProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The embedding provider could not process the document",
        ) from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="Markdown file must be UTF-8 encoded") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
