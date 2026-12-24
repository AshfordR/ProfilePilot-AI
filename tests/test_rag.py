from pathlib import Path
import asyncio

import numpy as np
import base64

from app.rag.chunker import chunk_text
from app.rag.embeddings import EmbeddingService
from app.rag.loaders import extract_markdown, extract_pdf, ingest_bytes
from app.rag.pipeline import RagPipeline
from app.rag.retriever import Retriever
from app.rag.store import FaissStore
from app.rag.models import Chunk, SearchResult
from app.rag.embeddings import EmbeddingProviderError
from app.main import read_cv_bytes, recover_knowledge_base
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


def test_faiss_store_marks_old_embedding_dimensions_not_ready(tmp_path: Path):
    store = FaissStore(tmp_path)
    store.replace(
        [
            __import__("app.rag.models", fromlist=["Chunk"]).Chunk(
                text="Previous local model vector",
                document="cv.pdf",
                page=1,
                checksum="b" * 64,
                chunk_id="b" * 12 + ":1",
            )
        ],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
    )

    migrated = FaissStore(tmp_path, expected_dimension=3)

    assert migrated.status["status"] == "not_ready"
    assert migrated.status["chunks"] == 0
    assert (tmp_path / "knowledge.faiss").exists()


def test_faiss_store_marks_different_embedding_model_not_ready(tmp_path: Path):
    store = FaissStore(tmp_path)
    store.replace(
        [
            __import__("app.rag.models", fromlist=["Chunk"]).Chunk(
                text="Previous model vector",
                document="cv.pdf",
                page=1,
                checksum="c" * 64,
                chunk_id="c" * 12 + ":1",
            )
        ],
        np.asarray([[1.0, 0.0]], dtype=np.float32),
        embedding_model="old-model",
    )

    migrated = FaissStore(tmp_path, expected_model="gemini-embedding-001")

    assert migrated.status["status"] == "not_ready"
    assert migrated.status["chunks"] == 0
    assert (tmp_path / "knowledge.json").exists()


def test_pipeline_uses_hosted_embeddings_and_keeps_faiss(tmp_path: Path):
    class FakeEmbeddings:
        dimensions = 2
        model = "gemini-embedding-001"

        async def embed(self, texts, *, task_type):
            assert task_type == "RETRIEVAL_DOCUMENT"
            return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    pipeline = RagPipeline(
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        embeddings=FakeEmbeddings(),
        chunk_size=700,
        chunk_overlap=120,
        retrieval_top_k=5,
        retrieval_min_score=0.35,
    )

    result = asyncio.run(
        pipeline.ingest_upload("cv.md", b"# Experience\nAshford built FastAPI services.")
    )

    assert result["status"] == "ingested"
    assert pipeline.store.status["status"] == "ready"
    assert (tmp_path / "knowledge" / "cv.md").exists()


def test_retriever_skips_embedding_when_index_is_not_ready():
    class EmptyStore:
        status = {"status": "not_ready"}

    class UnusedEmbeddings:
        async def embed(self, *_args, **_kwargs):
            raise AssertionError("Should not call hosted embeddings without an index")

    retriever = Retriever(UnusedEmbeddings(), EmptyStore(), top_k=5, minimum_score=0.35)

    assert asyncio.run(retriever.search("What projects has Ashford built?")) == []


def test_read_cv_bytes_decodes_render_secret_base64(tmp_path: Path):
    pdf_bytes = b"%PDF-1.4\nsample"
    cv_path = tmp_path / "Ashford_Rebelo_CV.pdf"
    cv_path.write_text(base64.b64encode(pdf_bytes).decode("ascii"), encoding="ascii")

    assert read_cv_bytes(cv_path) == pdf_bytes


def test_read_cv_bytes_rejects_invalid_secret(tmp_path: Path):
    cv_path = tmp_path / "Ashford_Rebelo_CV.pdf"
    cv_path.write_text("not a pdf", encoding="ascii")

    try:
        read_cv_bytes(cv_path)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid secret should be rejected")


def test_startup_recovers_missing_index_from_configured_cv(tmp_path: Path):
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Ashford rebuilt the knowledge base")
    cv_bytes = pdf.tobytes()
    pdf.close()
    cv_path = tmp_path / "Ashford_Rebelo_CV.pdf"
    cv_path.write_text(base64.b64encode(cv_bytes).decode("ascii"), encoding="ascii")

    class FakeEmbeddings:
        dimensions = 2
        model = "gemini-embedding-001"

        async def embed(self, texts, *, task_type):
            return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    pipeline = RagPipeline(
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        embeddings=FakeEmbeddings(),
        chunk_size=700,
        chunk_overlap=120,
        retrieval_top_k=5,
        retrieval_min_score=0.35,
    )

    recovered = asyncio.run(
        recover_knowledge_base(
            rag_pipeline=pipeline,
            cv_path=str(cv_path),
            base_dir=tmp_path,
        )
    )

    assert recovered is True
    assert pipeline.store.status == {
        "status": "ready",
        "documents": 1,
        "chunks": 1,
    }
    assert (tmp_path / "data" / "knowledge.faiss").exists()
    assert (tmp_path / "data" / "knowledge.json").exists()


def test_startup_missing_cv_keeps_index_not_ready(tmp_path: Path):
    class EmptyStore:
        data_dir = tmp_path / "data"
        status = {"status": "not_ready", "documents": 0, "chunks": 0}

    class EmptyPipeline:
        knowledge_dir = tmp_path / "knowledge"
        store = EmptyStore()

    recovered = asyncio.run(
        recover_knowledge_base(
            rag_pipeline=EmptyPipeline(),
            cv_path=str(tmp_path / "missing.pdf"),
            base_dir=tmp_path,
        )
    )

    assert recovered is False
    assert EmptyPipeline.store.status["status"] == "not_ready"


def test_startup_embedding_failure_keeps_index_not_ready(tmp_path: Path):
    cv_path = tmp_path / "Ashford_Rebelo_CV.pdf"
    cv_path.write_bytes(b"%PDF-1.4")

    class FailingStore:
        data_dir = tmp_path / "data"
        status = {"status": "not_ready", "documents": 0, "chunks": 0}

    class FailingPipeline:
        knowledge_dir = tmp_path / "knowledge"
        store = FailingStore()

        async def ingest_upload(self, filename, data):
            raise EmbeddingProviderError("Gemini embedding request failed with status 503")

    recovered = asyncio.run(
        recover_knowledge_base(
            rag_pipeline=FailingPipeline(),
            cv_path=str(cv_path),
            base_dir=tmp_path,
        )
    )

    assert recovered is False
    assert FailingPipeline.store.status["status"] == "not_ready"


def test_startup_skips_duplicate_ingestion_when_index_is_ready(tmp_path: Path):
    cv_path = tmp_path / "Ashford_Rebelo_CV.pdf"
    cv_path.write_bytes(b"%PDF-1.4")

    class ReadyStore:
        data_dir = tmp_path / "data"
        status = {"status": "ready", "documents": 1, "chunks": 3}

    class ReadyPipeline:
        knowledge_dir = tmp_path / "knowledge"
        store = ReadyStore()

        async def ingest_upload(self, filename, data):
            raise AssertionError("Already populated index must not be re-ingested")

    recovered = asyncio.run(
        recover_knowledge_base(
            rag_pipeline=ReadyPipeline(),
            cv_path=str(cv_path),
            base_dir=tmp_path,
        )
    )

    assert recovered is True


def test_structured_profile_contains_all_six_portfolio_awards():
    profile_path = Path(__file__).resolve().parents[1] / "app" / "knowledge" / "Ashford_Profile.md"
    chunks = extract_markdown(
        profile_path.read_bytes(),
        filename="Ashford_Profile.md",
        chunk_size=700,
        overlap=120,
        source="structured_profile",
    )

    awards_chunks = [chunk for chunk in chunks if chunk.section == "awards"]
    award_text = "\n".join(chunk.text for chunk in awards_chunks)
    for award in [
        "Technical Excellence Award",
        "Innovation Superstar Award",
        "Star of the Quarter Award",
        "Innovation Spark Award",
        "Applause Award",
        "On The Spot Award",
    ]:
        assert award in award_text
    assert all(chunk.source == "structured_profile" for chunk in awards_chunks)


def test_award_query_retrieves_complete_structured_award_section():
    class AwardStore:
        status = {"status": "ready"}
        chunks = [
            Chunk(
                text="- Technical Excellence Award\n- Innovation Superstar Award",
                document="Ashford_Profile.md",
                page=None,
                checksum="a" * 64,
                chunk_id="award:1",
                source="structured_profile",
                section="awards",
            ),
            Chunk(
                text="- Star of the Quarter Award\n- Innovation Spark Award",
                document="Ashford_Profile.md",
                page=None,
                checksum="a" * 64,
                chunk_id="award:2",
                source="structured_profile",
                section="awards",
            ),
            Chunk(
                text="- Applause Award\n- On The Spot Award",
                document="Ashford_Profile.md",
                page=None,
                checksum="a" * 64,
                chunk_id="award:3",
                source="structured_profile",
                section="awards",
            ),
        ]

        def search(self, *_args, **_kwargs):
            return []

    class AwardEmbeddings:
        async def embed(self, *_args, **_kwargs):
            return np.asarray([[1.0, 0.0]], dtype=np.float32)

    retriever = Retriever(AwardEmbeddings(), AwardStore(), top_k=5, minimum_score=0.35)
    results = asyncio.run(retriever.search("List all of Ashford's awards"))

    award_text = "\n".join(result.text for result in results)
    for award in [
        "Technical Excellence Award",
        "Innovation Superstar Award",
        "Star of the Quarter Award",
        "Innovation Spark Award",
        "Applause Award",
        "On The Spot Award",
    ]:
        assert award in award_text


def test_reingestion_replaces_document_without_duplicate_chunks(tmp_path: Path):
    class FakeEmbeddings:
        dimensions = 2
        model = "gemini-embedding-001"

        async def embed(self, texts, *, task_type):
            return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))

    pipeline = RagPipeline(
        knowledge_dir=tmp_path / "knowledge",
        data_dir=tmp_path / "data",
        embeddings=FakeEmbeddings(),
        chunk_size=700,
        chunk_overlap=120,
        retrieval_top_k=5,
        retrieval_min_score=0.35,
    )

    profile = b"# Profile\nAshford is a Generative AI Engineer."
    asyncio.run(pipeline.ingest_upload("Ashford_Profile.md", profile))
    first_count = len(pipeline.store.chunks)
    asyncio.run(pipeline.ingest_upload("Ashford_Profile.md", profile))

    assert len(pipeline.store.chunks) == first_count
    assert pipeline.store.status["documents"] == 1
