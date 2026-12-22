import asyncio

from app.rag.models import SearchResult
from app.services.chat_service import ChatService
from app.services.domain_guard import validate_professional_domain


class FakeRetriever:
    def __init__(self, results):
        self.results = results

    def search(self, _question):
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
                document="cv.pdf",
                page=1,
                score=0.72,
            )
        ]
    )
    llm = FakeLlm()
    service = ChatService(retriever=retriever, llm=llm)

    response = asyncio.run(
        service.answer("What is Ashford's LangGraph experience?", None)
    )

    assert "RAG" in response.answer
    assert response.sources[0].document == "cv.pdf"
    assert response.sources[0].page == 1
    assert "RAG systems" in llm.request[1]
    assert response.conversation_id


def test_chat_refuses_when_no_evidence_exists():
    service = ChatService(retriever=FakeRetriever([]), llm=FakeLlm())

    response = asyncio.run(
        service.answer("What is Ashford's Python experience?", None)
    )

    assert "don't have enough verified knowledge" in response.answer
    assert response.sources == []
