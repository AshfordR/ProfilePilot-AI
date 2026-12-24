import numpy as np
import re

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
        results = self.store.search(query_vector[0], max(self.top_k, 20))
        filtered = [result for result in results if result.score >= self.minimum_score]

        if re.search(r"\b(award|awards|recognition|recognitions|honor|honours)\b", question, re.I):
            award_results: list[SearchResult] = []
            for chunk in self.store.chunks:
                if chunk.section in {"awards", "recognition", "recognitions"}:
                    award_results.append(
                        SearchResult(
                            chunk_id=chunk.chunk_id,
                            text=chunk.text,
                            document=chunk.document,
                            page=chunk.page,
                            score=1.0,
                            source=chunk.source,
                        )
                    )
            seen = {result.chunk_id for result in award_results}
            award_results.extend(result for result in filtered if result.chunk_id not in seen)
            return award_results
        return filtered[:self.top_k]
