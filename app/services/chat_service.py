from __future__ import annotations

import uuid

from app.llm.gemini import GeminiProvider
from app.rag.retriever import Retriever
from app.schemas.chat import ChatResponse, ChatSource
from app.services.domain_guard import validate_professional_domain


class ChatService:
    def __init__(self, retriever: Retriever, llm: GeminiProvider) -> None:
        self.retriever = retriever
        self.llm = llm

    async def answer(self, question: str, conversation_id: str | None) -> ChatResponse:
        current_conversation = conversation_id or str(uuid.uuid4())

        if not validate_professional_domain(question):
            return ChatResponse(
                answer=(
                    "I can answer questions about Ashford Rebelo's professional experience, "
                    "skills, projects, education, and awards. Please ask a professional-domain question."
                ),
                conversation_id=current_conversation,
                sources=[],
            )

        results = self.retriever.search(question)
        if not results:
            return ChatResponse(
                answer=(
                    "I don't have enough verified knowledge in the available documents to answer "
                    "that accurately."
                ),
                conversation_id=current_conversation,
                sources=[],
            )

        evidence = "\n\n".join(
            f"[Source {index}] Document: {result.document}"
            f"{f'; Page: {result.page}' if result.page is not None else ''}\n"
            f"{result.text}"
            for index, result in enumerate(results, start=1)
        )
        system_prompt = (
            "You are Ashford Rebelo's professional portfolio assistant. "
            "Answer only from the evidence provided. Do not invent facts, infer confidential "
            "project details, or claim implementation beyond the source text. "
            "If the evidence is insufficient, say so clearly. Keep the answer concise and factual."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Verified evidence:\n{evidence}\n\n"
            "Answer in two to five short paragraphs or bullets."
        )
        answer = await self.llm.generate(system_prompt, user_prompt)
        sources = [
            ChatSource(
                document=result.document,
                page=result.page,
                excerpt=result.text[:500],
                score=round(result.score, 4),
            )
            for result in results
        ]
        return ChatResponse(
            answer=answer,
            conversation_id=current_conversation,
            sources=sources,
        )
