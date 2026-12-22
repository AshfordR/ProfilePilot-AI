import numpy as np

from app.rag.embeddings import EmbeddingService
from app.rag.models import SearchResult
from app.rag.store import FaissStore


class Retriever:
    def __init__(
        self,
        embeddings: EmbeddingService,
        store: FaissStore,
        top_k: int,
        minimum_score: float,
    ) -> None:
        self.embeddings = embeddings
        self.store = store
        self.top_k = top_k
        self.minimum_score = minimum_score

    @property
    def is_ready(self) -> bool:
        return self.store.status["status"] == "ready"

    async def search(self, question: str) -> list[SearchResult]:
        if not self.is_ready:
            return []
        query_vector = await self.embeddings.embed(
            [question],
            task_type="RETRIEVAL_QUERY",
        )
        results = self.store.search(query_vector[0], self.top_k)
        return [result for result in results if result.score >= self.minimum_score]
