import asyncio

from app.rag.models import SearchResult
from app.services.chat_service import ChatService
from app.services.conversation_store import ConversationStore
from app.services.domain_guard import validate_professional_domain


class FakeRetriever:
    def __init__(self, results, *, ready=True):
        self.results = results
        self.last_question = None
        self.is_ready = ready

    async def search(self, question):
        self.last_question = question
        return self.results


class FakeLlm:
    def __init__(self):
        self.request = None

    async def generate(self, system_prompt, user_prompt):
        self.request = (system_prompt, user_prompt)
        return "Ashford has RAG and LangGraph experience."


def test_domain_guard_accepts_professional_question():
    assert validate_professional_domain("What RAG experience does Ashford have?")


def test_domain_guard_rejects_unrelated_question():
    assert not validate_professional_domain("What is the weather in London?")


def test_chat_returns_structured_sources():
    retriever = FakeRetriever(
        [
            SearchResult(
                text="Ashford built RAG systems with LangGraph.",
                chunk_id="abc123:1",
                document="cv.pdf",
                page=1,
                score=0.72,
            )
        ]
    )
    llm = FakeLlm()
    service = ChatService(
        retriever=retriever,
        llm=llm,
        conversations=ConversationStore(),
    )

    response = asyncio.run(
        service.answer("What is Ashford's LangGraph experience?", None)
    )

    assert "RAG" in response.answer
    assert response.sources[0].document == "cv.pdf"
    assert response.sources[0].page == 1
    assert response.sources[0].source_id == "abc123:1"
    assert "RAG systems" in llm.request[1]
    assert response.conversation_id


def test_chat_refuses_when_no_evidence_exists():
    service = ChatService(
        retriever=FakeRetriever([], ready=True),
        llm=FakeLlm(),
        conversations=ConversationStore(),
    )

    response = asyncio.run(
        service.answer("What is Ashford's Python experience?", None)
    )

    assert "don't have enough verified knowledge" in response.answer
    assert response.sources == []


def test_chat_reports_unready_index_without_calling_embedding_service():
    retriever = FakeRetriever([], ready=False)
    service = ChatService(retriever, FakeLlm(), ConversationStore())

    response = asyncio.run(service.answer("What projects has Ashford built?", None))

    assert "knowledge index is not ready" in response.answer
    assert retriever.last_question is None


def test_followup_uses_history_for_retrieval_and_prompt():
    retriever = FakeRetriever(
        [
            SearchResult(
                chunk_id="source:1",
                text="Ashford built RAG systems with LangGraph.",
                document="cv.pdf",
                page=1,
                score=0.72,
            )
        ]
    )
    llm = FakeLlm()
    conversations = ConversationStore()
    service = ChatService(retriever, llm, conversations)
    first = asyncio.run(service.answer("What is Ashford's LangGraph experience?", None))
    asyncio.run(service.answer("Can you explain that?", first.conversation_id))

    assert "LangGraph" in retriever.last_question
    assert "Can you explain that?" in retriever.last_question
    assert "Ashford has RAG and LangGraph experience." in llm.request[1]
    assert len(conversations.history(first.conversation_id)) == 4


def test_conversation_store_expires_idle_context_and_caps_history_and_count():
    now = [0.0]
    store = ConversationStore(
        ttl_seconds=60,
        max_messages=3,
        max_conversations=1,
        clock=lambda: now[0],
    )
    store.append_turn("first", "question 1", "answer 1")
    store.append_turn("first", "question 2", "answer 2")
    assert len(store.history("first")) == 2

    store.append_turn("second", "question", "answer")
    assert store.history("first") == []
    assert len(store.history("second")) == 2

    now[0] = 60.0
    assert store.history("second") == []


def test_conversations_do_not_share_history():
    store = ConversationStore()
    store.append_turn("first", "first question", "first answer")

    assert store.history("second") == []


def test_prior_domain_context_does_not_whitelist_unrelated_questions():
    conversations = ConversationStore()
    conversations.append_turn(
        "known",
        "What is Ashford's Python experience?",
        "Ashford has Python experience.",
    )
    retriever = FakeRetriever([])
    service = ChatService(retriever, FakeLlm(), conversations)

    response = asyncio.run(service.answer("What is the weather in London?", "known"))

    assert "professional-domain question" in response.answer
    assert retriever.last_question is None
