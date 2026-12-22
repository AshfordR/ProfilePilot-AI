import hashlib
from pathlib import Path

import pymupdf

from app.rag.chunker import chunk_text
from app.rag.models import Chunk


def pdf_checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pdf(data: bytes, *, filename: str, chunk_size: int, overlap: int) -> list[Chunk]:
    checksum = pdf_checksum(data)
    chunks: list[Chunk] = []
    with pymupdf.open(stream=data, filetype="pdf") as document:
        for page_number, page in enumerate(document, start=1):
            page_text = page.get_text("text")
            chunks.extend(
                chunk_text(
                    page_text,
                    document=filename,
                    checksum=checksum,
                    page=page_number,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            )
    return chunks


def extract_markdown(data: bytes, *, filename: str, chunk_size: int, overlap: int) -> list[Chunk]:
    checksum = hashlib.sha256(data).hexdigest()
    text = data.decode("utf-8")
    return chunk_text(
        text,
        document=filename,
        checksum=checksum,
        page=None,
        chunk_size=chunk_size,
        overlap=overlap,
    )


def ingest_bytes(
    data: bytes,
    *,
    filename: str,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(data, filename=filename, chunk_size=chunk_size, overlap=overlap)
    if suffix in {".md", ".markdown"}:
        return extract_markdown(data, filename=filename, chunk_size=chunk_size, overlap=overlap)
    raise ValueError("Only PDF and Markdown documents are supported")
