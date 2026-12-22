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
        chunks = ingest_bytes(
            data,
            filename=filename,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
        )
        if not chunks:
            raise ValueError("The document contained no usable text")

        all_chunks = [
            existing_chunk
            for existing_chunk in self.store.chunks
            if existing_chunk.document != filename
        ]
        all_chunks.extend(chunks)
        all_vectors = await self.embeddings.embed(
            [chunk.text for chunk in all_chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )
        self.store.replace(all_chunks, all_vectors, embedding_model=self.embeddings.model)
        stored_path = self.knowledge_dir / filename
        stored_path.write_bytes(data)
        return {
            "status": "ingested",
            "document": filename,
            "chunks": len(chunks),
        }
