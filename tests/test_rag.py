from pathlib import Path

import numpy as np

from app.rag.chunker import chunk_text
from app.rag.loaders import extract_markdown, extract_pdf
from app.rag.store import FaissStore
import pymupdf


def test_markdown_is_chunked_with_metadata():
    chunks = extract_markdown(
        b"# Experience\nAshford built FastAPI RAG services.",
        filename="experience.md",
        chunk_size=700,
        overlap=120,
    )

    assert len(chunks) == 1
    assert chunks[0].document == "experience.md"
    assert chunks[0].page is None
    assert "FastAPI RAG" in chunks[0].text
    assert chunks[0].checksum
    assert chunks[0].chunk_id


def test_chunker_preserves_overlap_and_page_metadata():
    text = "A" * 700 + "\n" + "B" * 700
    chunks = chunk_text(
        text,
        document="cv.pdf",
        checksum="a" * 64,
        page=2,
        chunk_size=700,
        overlap=100,
    )

    assert len(chunks) >= 2
    assert all(chunk.document == "cv.pdf" for chunk in chunks)
    assert all(chunk.page == 2 for chunk in chunks)


def test_pdf_is_extracted_with_page_metadata():
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Ashford is a Generative AI Engineer")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    chunks = extract_pdf(
        pdf_bytes,
        filename="cv.pdf",
        chunk_size=700,
        overlap=120,
    )

    assert len(chunks) == 1
    assert chunks[0].document == "cv.pdf"
    assert chunks[0].page == 1
    assert "Generative AI Engineer" in chunks[0].text


def test_faiss_store_persists_and_searches(tmp_path: Path):
    chunks = [
        __import__("app.rag.models", fromlist=["Chunk"]).Chunk(
            text="Python FastAPI RAG engineering",
            document="cv.pdf",
            page=1,
            checksum="a" * 64,
            chunk_id="a" * 12 + ":1",
        )
    ]
    vectors = np.asarray([[1.0, 0.0]], dtype=np.float32)

    store = FaissStore(tmp_path)
    store.replace(chunks, vectors)
    loaded = FaissStore(tmp_path)
    results = loaded.search(np.asarray([1.0, 0.0], dtype=np.float32), 1)

    assert loaded.status["status"] == "ready"
    assert loaded.status["documents"] == 1
    assert loaded.status["chunks"] == 1
    assert results[0].text == "Python FastAPI RAG engineering"
    assert results[0].document == "cv.pdf"
    assert results[0].page == 1
