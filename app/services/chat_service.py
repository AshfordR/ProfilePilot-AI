from __future__ import annotations

import re
import uuid

from app.llm.gemini import GeminiProvider
from app.rag.retriever import Retriever
from app.schemas.chat import ChatResponse, ChatSource
from app.services.conversation_store import ConversationStore
from app.services.domain_guard import validate_professional_domain

CONTEXTUAL_REFERENCES = {
    "that",
    "this",
    "it",
    "they",
    "them",
    "their",
    "those",
    "these",
    "his",
    "her",
    "its",
    "there",
    "more",
    "else",
    "elaborate",
    "expand",
    "explain",
    "detail",
}


class ChatService:
    def __init__(
        self,
        retriever: Retriever,
        llm: GeminiProvider,
        conversations: ConversationStore,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.conversations = conversations

    async def answer(self, question: str, conversation_id: str | None) -> ChatResponse:
        current_conversation = conversation_id or str(uuid.uuid4())
        history = self.conversations.history(current_conversation)
        prior_user_questions = [
            message["content"] for message in history if message["role"] == "user"
        ]
        words = set(re.findall(r"\w+", question.lower()))
        is_contextual_follow_up = (
            bool(prior_user_questions)
            and len(words) <= 12
            and bool(words & CONTEXTUAL_REFERENCES)
        )

        if not validate_professional_domain(question) and not is_contextual_follow_up:
            return ChatResponse(
                answer=(
                    "I can answer questions about Ashford Rebelo's professional experience, "
                    "skills, projects, education, and awards. Please ask a professional-domain question."
                ),
                conversation_id=current_conversation,
                sources=[],
            )

        if not self.retriever.is_ready:
            return ChatResponse(
                answer=(
                    "The knowledge index is not ready. Please retry after an administrator "
                    "uploads the CV or other approved knowledge documents."
                ),
                conversation_id=current_conversation,
                sources=[],
            )

        retrieval_query = " ".join([*prior_user_questions[-2:], question])
        results = await self.retriever.search(retrieval_query)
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
            "The conversation history is only for resolving follow-up references; "
            "it is not verified evidence and must not be used as a factual source.\n\n"
            f"Conversation history:\n{self._format_history(history)}\n\n"
            f"Current question: {question}\n\n"
            f"Verified evidence:\n{evidence}\n\n"
            "Answer in two to five short paragraphs or bullets."
        )
        answer = await self.llm.generate(system_prompt, user_prompt)
        sources = [
            ChatSource(
                source_id=result.chunk_id,
                document=result.document,
                page=result.page,
                excerpt=result.text[:500],
                score=round(result.score, 4),
            )
            for result in results
        ]
        self.conversations.append_turn(current_conversation, question, answer)
        return ChatResponse(
            answer=answer,
            conversation_id=current_conversation,
            sources=sources,
        )

    @staticmethod
    def _format_history(history: list[dict[str, str]]) -> str:
        if not history:
            return "(No prior turns.)"
        return "\n".join(
            f"{message['role'].title()}: {message['content']}" for message in history
        )
