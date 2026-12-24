from __future__ import annotations

import re
import uuid

from app.llm.gemini import GeminiProvider
from app.rag.models import SearchResult
from app.rag.retriever import Retriever
from app.schemas.chat import ChatResponse, ChatSource
from app.services.conversation_store import ConversationStore
from app.services.domain_guard import (
    is_confidential_request,
    is_credential_request,
    PRIVATE_CREDENTIAL_RESPONSE,
    validate_professional_domain,
)

_MARKDOWN_ESCAPE_RE = re.compile(r"```[\s\S]*?```|`[^`\n]+`|(\\+)([*_#])")


def _normalize_markdown_escapes(text: str) -> str:
    """Remove single-backslash escapes before Markdown markers outside code blocks/spans."""

    def _replace(match: re.Match[str]) -> str:
        backslashes = match.group(1)
        if backslashes is None:
            return match.group(0)
        if len(backslashes) == 1:
            return match.group(2)
        return match.group(0)

    return _MARKDOWN_ESCAPE_RE.sub(_replace, text)


def _format_excerpt(text: str, max_length: int = 500) -> str:
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) <= max_length:
        return cleaned
    truncated = cleaned[:max_length]
    boundary = truncated.rfind(" ")
    if boundary > max_length // 2:
        truncated = truncated[:boundary]
    return f"{truncated.rstrip(' ,;:-')}…"


def _deduplicate_sources(results: list[SearchResult]) -> list[ChatSource]:
    best_by_location: dict[tuple[str, int | None], SearchResult] = {}
    for result in results:
        key = (result.document, result.page)
        existing = best_by_location.get(key)
        if existing is None or result.score > existing.score:
            best_by_location[key] = result

    ordered = sorted(
        best_by_location.values(),
        key=lambda item: item.score,
        reverse=True,
    )
    return [
        ChatSource(
            source_id=result.chunk_id,
            document=result.document,
            page=result.page,
            excerpt=_format_excerpt(result.text),
            score=round(result.score, 4),
        )
        for result in ordered
    ]

CONTEXTUAL_REFERENCES = {
    "that",
    "this",
    "it",
    "they",
    "them",
    "their",
    "those",
    "these",
    "its",
    "there",
    "more",
    "else",
    "elaborate",
    "expand",
    "explain",
    "detail",
    "achievements",
    "project",
    "projects",
    "awards",
    "skills",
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

        if is_credential_request(question):
            return ChatResponse(
                answer=PRIVATE_CREDENTIAL_RESPONSE,
                conversation_id=current_conversation,
                sources=[],
            )

        if is_confidential_request(question):
            return ChatResponse(
                answer=(
                    "I can only discuss Ashford Rebelo's public professional portfolio information "
                    "and cannot provide confidential, private, credential, or unpublished client details."
                ),
                conversation_id=current_conversation,
                sources=[],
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
            "Never disclose credentials, secrets, private personal details, unpublished client "
            "information, or confidential company data. "
            "Answer the user's question directly and concisely when the evidence identifies it. "
            "Do not repeat document filenames or page numbers as the answer; they belong only in source citations. "
            "If the evidence is insufficient, say so clearly rather than guessing. "
            "When formatting helps readability, use standard Markdown for headings, emphasis, "
            "and lists. Do not escape Markdown delimiters (write **bold**, not \\*\\*bold\\*\\*), "
            "and do not wrap the entire answer in a code block."
            "Format the response in clean GitHub-Flavored Markdown using short paragraphs, "
            "clear section headings or bold labels, and bullet lists where helpful. "
            "Do not escape Markdown formatting characters (write **Bold:**, never \\*\\*Bold:\\*\\*). "
            "Do not append raw source excerpts, citation lists, or retrieval metadata to the answer; "
            "sources are returned separately by the API."
        )
        user_prompt = (
            "The conversation history is only for resolving follow-up references; "
            "it is not verified evidence and must not be used as a factual source.\n\n"
            f"Conversation history:\n{self._format_history(history)}\n\n"
            f"Current question: {question}\n\n"
            f"Verified evidence:\n{evidence}\n\n"
            "Answer in two to five short paragraphs or bullets."
        )
        raw_answer = await self.llm.generate(system_prompt, user_prompt)
        answer = _normalize_markdown_escapes(raw_answer)
        sources = _deduplicate_sources(results)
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
