import re

from app.rag.models import Chunk


def chunk_text(
    text: str,
    *,
    document: str,
    checksum: str,
    page: int | None,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    normalized = re.sub(r"[ \t]+", " ", text)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    chunks: list[Chunk] = []
    start = 0
    chunk_number = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        if end < len(normalized):
            boundary = normalized.rfind("\n", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunk_number += 1
            chunk_id = f"{checksum[:12]}:{chunk_number}"
            chunks.append(
                Chunk(
                    text=chunk,
                    document=document,
                    page=page,
                    checksum=checksum,
                    chunk_id=chunk_id,
                )
            )
        start = max(end - overlap, end)
    return chunks
