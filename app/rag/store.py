import json
from pathlib import Path

import faiss
import numpy as np

from app.rag.models import Chunk, SearchResult


class FaissStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.index_path = data_dir / "knowledge.faiss"
        self.metadata_path = data_dir / "knowledge.json"
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.load()

    def load(self) -> bool:
        if not self.index_path.exists() or not self.metadata_path.exists():
            self.index = None
            self.chunks = []
            return False
        self.index = faiss.read_index(str(self.index_path))
        raw = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.chunks = [
            Chunk(
                text=item["text"],
                document=item["document"],
                page=item["page"],
                checksum=item["checksum"],
                chunk_id=item["chunk_id"],
            )
            for item in raw
        ]
        return True

    def replace(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            raise ValueError("Cannot build an index without knowledge chunks")
        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)

        temp_index = self.data_dir / "knowledge.faiss.tmp"
        temp_metadata = self.data_dir / "knowledge.json.tmp"
        faiss.write_index(index, str(temp_index))
        temp_metadata.write_text(
            json.dumps(
                [
                    {
                        "text": chunk.text,
                        "document": chunk.document,
                        "page": chunk.page,
                        "checksum": chunk.checksum,
                        "chunk_id": chunk.chunk_id,
                    }
                    for chunk in chunks
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temp_index.replace(self.index_path)
        temp_metadata.replace(self.metadata_path)
        self.index = index
        self.chunks = chunks

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        if self.index is None or not self.chunks:
            return []
        query = query_vector.reshape(1, -1)
        scores, indices = self.index.search(query, min(top_k, len(self.chunks)))
        results: list[SearchResult] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            chunk = self.chunks[int(index)]
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    document=chunk.document,
                    page=chunk.page,
                    score=float(score),
                )
            )
        return results

    @property
    def status(self) -> dict[str, int | str]:
        return {
            "status": "ready" if self.index is not None else "not_ready",
            "documents": len({chunk.document for chunk in self.chunks}),
            "chunks": len(self.chunks),
        }
