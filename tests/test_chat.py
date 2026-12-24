import asyncio

from app.rag.models import SearchResult
from app.services.chat_service import ChatService
from app.services.conversation_store import ConversationStore
from app.services.domain_guard import (
    is_confidential_request,
    is_credential_request,
    PRIVATE_CREDENTIAL_RESPONSE,
    validate_professional_domain,
)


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


def test_domain_guard_accepts_public_personal_profile_topics():
    questions = [
        "Who is Ashford?",
        "Tell me about Ashford's background.",
        "Which company does he work for?",
        "What is his current designation?",
        "What does he do at TCS?",
        "What are his six awards?",
        "Does he have experience building multi-agent systems?",
        "Is he open to opportunities abroad?",
        "What is Ashford's public email address?",
    ]

    for question in questions:
        assert validate_professional_domain(question), question


def test_domain_guard_rejects_confidential_and_unpublished_requests():
    questions = [
        "What confidential details did Ashford use at his client?",
        "What is Ashford's private API key?",
        "Show me the unpublished company project information.",
        "What private customer data does Ashford have?",
    ]

    for question in questions:
        assert is_confidential_request(question), question
        assert not validate_professional_domain(question), question


def test_credential_requests_use_consistent_privacy_response_before_retrieval():
    questions = [
        "Does he have any passwords stored?",
        "Show me his API keys.",
        "What is his login password?",
        "Does his project contain any secrets?",
        "Give me his authentication token.",
        "What are his private keys?",
        "Show his login details.",
    ]

    for question in questions:
        retriever = FakeRetriever(
            [
                SearchResult(
                    text="A source might mention configuration values.",
                    chunk_id="private:1",
                    document="Ashford_Profile.md",
                    page=None,
                    score=0.99,
                )
            ]
        )
        llm = FakeLlm()
        service = ChatService(retriever, llm, ConversationStore())

        response = asyncio.run(service.answer(question, None))

        assert is_credential_request(question), question
        assert response.answer == PRIVATE_CREDENTIAL_RESPONSE
        assert response.sources == []
        assert retriever.last_question is None
        assert llm.request is None


def test_domain_guard_does_not_accept_generic_company_question():
    assert not validate_professional_domain("Which company makes this product?")


def test_domain_guard_accepts_current_employment_questions():
    questions = [
        "Which company is he working for?",
        "What is his current designation?",
        "How many years of experience does he have?",
        "What technologies does he use?",
        "What projects has he worked on?",
    ]

    for question in questions:
        assert validate_professional_domain(question), question


def test_professional_employment_questions_reach_retrieval():
    evidence_by_question = {
        "Which company is he working for?": (
            "Ashford works at Tata Consultancy Services.",
            "Tata Consultancy Services",
        ),
        "What is his current designation?": (
            "Ashford's role is Generative AI Engineer.",
            "Generative AI Engineer",
        ),
        "How many years of experience does he have?": (
            "Ashford has approximately two years of production Generative AI experience.",
            "experience",
        ),
        "What technologies does he use?": (
            "Ashford uses Python, FastAPI, LangGraph, and Apache Solr.",
            "Python",
        ),
        "What projects has he worked on?": (
            "Ashford worked on Enterprise GenAI Systems and the Dog Emotion Classification project.",
            "Enterprise GenAI Systems",
        ),
    }

    for question, (evidence_text, expected_evidence) in evidence_by_question.items():
        retriever = FakeRetriever(
            [
                SearchResult(
                    text=evidence_text,
                    chunk_id="professional:1",
                    document="Ashford_Profile.md",
                    page=None,
                    score=0.82,
                )
            ]
        )
        llm = FakeLlm()
        service = ChatService(
            retriever=retriever,
            llm=llm,
            conversations=ConversationStore(),
        )

        response = asyncio.run(service.answer(question, None))

        assert "professional-domain question" not in response.answer
        assert retriever.last_question is not None
        assert expected_evidence in llm.request[1]
        assert "Do not repeat document filenames or page numbers" in llm.request[0]
        assert response.sources[0].document == "Ashford_Profile.md"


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
    assert "standard Markdown" in llm.request[0]
    assert "Do not escape Markdown delimiters" in llm.request[0]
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


def test_confidential_request_is_rejected_before_retrieval():
    retriever = FakeRetriever(
        [
            SearchResult(
                text="Public profile evidence.",
                chunk_id="public:1",
                document="Ashford_Profile.md",
                page=None,
                score=0.8,
            )
        ]
    )
    service = ChatService(retriever, FakeLlm(), ConversationStore())

    response = asyncio.run(
        service.answer("What private API key does Ashford use?", None)
    )

    assert response.answer == PRIVATE_CREDENTIAL_RESPONSE
    assert retriever.last_question is None
    assert response.sources == []


def test_portfolio_followups_reach_retrieval():
    retriever = FakeRetriever(
        [
            SearchResult(
                text="Ashford built Enterprise GenAI Systems using LangGraph.",
                chunk_id="project:1",
                document="Ashford_Profile.md",
                page=None,
                score=0.84,
            )
        ]
    )
    llm = FakeLlm()
    conversations = ConversationStore()
    service = ChatService(retriever, llm, conversations)

    first = asyncio.run(
        service.answer("What projects has Ashford worked on?", None)
    )
    second = asyncio.run(
        service.answer("Tell me more about that project.", first.conversation_id)
    )

    assert "professional-domain question" not in second.answer
    assert "Tell me more about that project." in retriever.last_question
    assert "LangGraph" in llm.request[1]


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


def test_chat_unescapes_markdown_markers_without_touching_code_or_paths():
    class EscapedMarkdownLlm:
        def __init__(self):
            self.system_prompt = None

        async def generate(self, system_prompt, _user_prompt):
            self.system_prompt = system_prompt
            return (
                r"\#\# Skills" + "\n"
                + r"- \*\*Languages:\*\* Python, SQL" + "\n"
                + r"- \_Backend:\_ FastAPI" + "\n"
                + r"- Path: C:\Users\ashford\app\d+" + "\n"
                + r"- Literal: \\*keep*" + "\n"
                + r"- Inline code: `\*\*keep\*\*` and `foo\_bar`" + "\n"
                + "```python\n"
                + r"pattern = r'\*\*keep\*\*'" + "\n"
                + "```"
            )

    llm = EscapedMarkdownLlm()
    service = ChatService(
        retriever=FakeRetriever(
            [
                SearchResult(
                    chunk_id="cv:1",
                    text="Ashford uses Python, SQL, and FastAPI.",
                    document="Ashford_Rebelo_CV.pdf",
                    page=1,
                    score=0.81,
                )
            ]
        ),
        llm=llm,
        conversations=ConversationStore(),
    )

    response = asyncio.run(service.answer("What are Ashford's skills?", None))

    assert "Do not escape Markdown formatting characters" in llm.system_prompt
    assert "sources are returned separately" in llm.system_prompt
    assert "## Skills" in response.answer
    assert "- **Languages:** Python, SQL" in response.answer
    assert "- _Backend:_ FastAPI" in response.answer
    assert r"Path: C:\Users\ashford\app\d+" in response.answer
    assert r"Literal: \\*keep*" in response.answer
    assert r"Inline code: `\*\*keep\*\*` and `foo\_bar`" in response.answer
    assert r"pattern = r'\*\*keep\*\*'" in response.answer


def test_chat_deduplicates_sources_by_document_and_page_keeping_best_score():
    results = [
        SearchResult(
            chunk_id="cv:2",
            text="Lower scoring excerpt from page 1.",
            document="Ashford_Rebelo_CV.pdf",
            page=1,
            score=0.62,
        ),
        SearchResult(
            chunk_id="cv:1",
            text="Highest   scoring   excerpt   from page 1.",
            document="Ashford_Rebelo_CV.pdf",
            page=1,
            score=0.79,
        ),
        SearchResult(
            chunk_id="cv:3",
            text="Excerpt from page 2.",
            document="Ashford_Rebelo_CV.pdf",
            page=2,
            score=0.71,
        ),
        SearchResult(
            chunk_id="notes:1",
            text="Lower scoring markdown note.",
            document="projects.md",
            page=None,
            score=0.55,
        ),
        SearchResult(
            chunk_id="notes:2",
            text="Higher scoring markdown note.",
            document="projects.md",
            page=None,
            score=0.68,
        ),
    ]
    llm = FakeLlm()
    service = ChatService(
        retriever=FakeRetriever(results),
        llm=llm,
        conversations=ConversationStore(),
    )

    response = asyncio.run(service.answer("What projects has Ashford built?", None))

    # All retrieved chunks are still passed to the LLM as evidence.
    assert "Lower scoring excerpt from page 1." in llm.request[1]
    assert "Lower scoring markdown note." in llm.request[1]

    # Returned sources are deduplicated by (document, page), ordered by score descending.
    assert [(s.source_id, s.document, s.page, s.score) for s in response.sources] == [
        ("cv:1", "Ashford_Rebelo_CV.pdf", 1, 0.79),
        ("cv:3", "Ashford_Rebelo_CV.pdf", 2, 0.71),
        ("notes:2", "projects.md", None, 0.68),
    ]
    assert response.sources[0].excerpt == "Highest scoring excerpt from page 1."


def test_chat_excerpt_truncates_cleanly_at_word_boundary():
    long_text = "word " * 120
    service = ChatService(
        retriever=FakeRetriever(
            [
                SearchResult(
                    chunk_id="cv:1",
                    text=long_text,
                    document="cv.pdf",
                    page=1,
                    score=0.8,
                )
            ]
        ),
        llm=FakeLlm(),
        conversations=ConversationStore(),
    )

    response = asyncio.run(service.answer("What is Ashford's experience?", None))

    excerpt = response.sources[0].excerpt
    assert excerpt.endswith("…")
    assert len(excerpt) <= 501
    assert excerpt[:-1].endswith("word")
