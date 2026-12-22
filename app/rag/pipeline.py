from pathlib import Path

from app.rag.embeddings import EmbeddingService
from app.rag.loaders import ingest_bytes
from app.rag.store import FaissStore


class RagPipeline:
    def __init__(
        self,
        *,
        knowledge_dir: Path,
        data_dir: Path,
        embeddings: EmbeddingService,
        chunk_size: int,
        chunk_overlap: int,
        retrieval_top_k: int,
        retrieval_min_score: float,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings
        self.store = FaissStore(
            data_dir,
            expected_dimension=embeddings.dimensions,
            expected_model=embeddings.model,
        )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.retrieval_top_k = retrieval_top_k
        self.retrieval_min_score = retrieval_min_score

    async def ingest_upload(self, filename: str, data: bytes) -> dict[str, int | str]:
        return (await self.ingest_documents([(filename, data)]))[0]

    async def ingest_documents(
        self,
        documents: list[tuple[str, bytes]],
    ) -> list[dict[str, int | str]]:
        if not documents:
            return []

        chunks_by_document: dict[str, list] = {}
        for filename, data in documents:
            chunks = ingest_bytes(
                data,
                filename=filename,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
            )
            if not chunks:
                raise ValueError(f"Document contained no usable text: {filename}")
            chunks_by_document[filename] = chunks

        replacement_names = set(chunks_by_document)
        all_chunks = [
            existing_chunk
            for existing_chunk in self.store.chunks
            if existing_chunk.document not in replacement_names
        ]
        all_chunks.extend(
            chunk
            for chunks in chunks_by_document.values()
            for chunk in chunks
        )
        all_vectors = await self.embeddings.embed(
            [chunk.text for chunk in all_chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
        self.store.replace(all_chunks, all_vectors, embedding_model=self.embeddings.model)
        documents_by_name = dict(documents)
        for filename in chunks_by_document:
            stored_path = self.knowledge_dir / filename
            stored_path.write_bytes(documents_by_name[filename])
        return [
            {
                "status": "ingested",
                "document": filename,
                "chunks": len(chunks),
            }
            for filename, chunks in chunks_by_document.items()
        ]
