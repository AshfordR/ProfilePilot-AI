import re


PROFESSIONAL_TERMS = (
    "ashford",
    "tcs",
    "tata",
    "experience",
    "project",
    "skill",
    "python",
    "fastapi",
    "langgraph",
    "llm",
    "rag",
    "solr",
    "agent",
    "ai",
    "education",
    "college",
    "award",
    "genai",
    "postgresql",
    "docker",
)


def validate_professional_domain(question: str) -> bool:
    normalized = re.sub(r"[^\w\s]", " ", question.lower())
    words = set(normalized.split())
    if not words:
        return False
    return any(
        term == word or term in normalized
        for term in PROFESSIONAL_TERMS
        for word in words
    )
