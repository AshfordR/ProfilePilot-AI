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

EMPLOYMENT_TERMS = (
    "company",
    "employer",
    "working",
    "work",
    "works",
    "employed",
    "job",
    "designation",
    "role",
    "title",
    "position",
)

EXPERIENCE_TERMS = (
    "experience",
    "years",
    "year",
    "career",
)

TECHNOLOGY_TERMS = (
    "technology",
    "technologies",
    "tech",
    "stack",
    "tools",
    "framework",
    "frameworks",
)

PORTFOLIO_SUBJECT_TERMS = (
    "ashford",
    "his",
    "he",
    "him",
    "your",
    "yourself",
)


def validate_professional_domain(question: str) -> bool:
    normalized = re.sub(r"[^\w\s]", " ", question.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    words = set(normalized.split())
    if not words:
        return False

    for term in PROFESSIONAL_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            return True

    has_portfolio_subject = bool(words & set(PORTFOLIO_SUBJECT_TERMS))
    if not has_portfolio_subject:
        return False

    return bool(
        words & set(EMPLOYMENT_TERMS)
        or words & set(EXPERIENCE_TERMS)
        or words & set(TECHNOLOGY_TERMS)
        or bool(re.search(r"\b(project|projects|award|awards|education|certification|certifications|skill|skills)\b", normalized))
    )
