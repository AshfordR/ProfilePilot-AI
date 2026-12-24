import hashlib
from pathlib import Path

import pymupdf
import re

from app.rag.chunker import chunk_text
from app.rag.models import Chunk


def pdf_checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_pdf(
    data: bytes,
    *,
    filename: str,
    chunk_size: int,
    overlap: int,
    source: str = "cv",
) -> list[Chunk]:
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
                    source=source,
                )
            )
    return chunks


def extract_markdown(
    data: bytes,
    *,
    filename: str,
    chunk_size: int,
    overlap: int,
    source: str = "portfolio",
) -> list[Chunk]:
    checksum = hashlib.sha256(data).hexdigest()
    text = data.decode("utf-8")
    if source == "structured_profile":
        return extract_structured_profile(
            text,
            filename=filename,
            checksum=checksum,
            chunk_size=chunk_size,
            overlap=overlap,
        )
    return chunk_text(
        text,
        document=filename,
        checksum=checksum,
        page=None,
        chunk_size=chunk_size,
        overlap=overlap,
        source=source,
    )


def extract_structured_profile(
    text: str,
    *,
    filename: str,
    checksum: str,
    chunk_size: int,
    overlap: int,
) -> list[Chunk]:
    heading_pattern = re.compile(r"^##\s+(.+?)\s*$", re.MULTILINE)
    matches = list(heading_pattern.finditer(text))
    chunks: list[Chunk] = []
    if not matches:
        return chunk_text(
            text,
            document=filename,
            checksum=checksum,
            page=None,
            chunk_size=chunk_size,
            overlap=overlap,
            source="structured_profile",
            section=None,
        )

    preamble = text[:matches[0].start()].strip()
    sections: list[tuple[str, str]] = []
    if preamble:
        sections.append(("profile", preamble))
    for index, match in enumerate(matches):
        section_name = re.sub(r"\s+", "_", match.group(1).strip().lower())
        section_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section_text = text[match.start():section_end].strip()
        sections.append((section_name, section_text))

    for section_name, section_text in sections:
        chunks.extend(
            chunk_text(
                section_text,
                document=filename,
                checksum=checksum,
                page=None,
                chunk_size=chunk_size,
                overlap=overlap,
                source="structured_profile",
                section=section_name,
            )
        )
    return chunks


def ingest_bytes(
    data: bytes,
    *,
    filename: str,
    chunk_size: int,
    overlap: int,
    source: str = "unknown",
) -> list[Chunk]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(
            data,
            filename=filename,
            chunk_size=chunk_size,
            overlap=overlap,
            source=source if source != "unknown" else "cv",
        )
    if suffix in {".md", ".markdown"}:
        return extract_markdown(
            data,
            filename=filename,
            chunk_size=chunk_size,
            overlap=overlap,
            source=source if source != "unknown" else "portfolio",
        )
    raise ValueError("Only PDF and Markdown documents are supported")
