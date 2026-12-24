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

PROFILE_TOPIC_TERMS = (
    "about",
    "background",
    "biography",
    "bio",
    "introduction",
    "introduce",
    "personal",
    "company",
    "employer",
    "working",
    "work",
    "works",
    "worked",
    "employed",
    "job",
    "designation",
    "role",
    "title",
    "position",
    "experience",
    "years",
    "year",
    "career",
    "technology",
    "technologies",
    "tech",
    "stack",
    "tools",
    "framework",
    "frameworks",
    "skill",
    "skills",
    "expertise",
    "project",
    "projects",
    "achievement",
    "achievements",
    "award",
    "awards",
    "recognition",
    "recognitions",
    "education",
    "certification",
    "certifications",
    "degree",
    "college",
    "portfolio",
    "resume",
    "cv",
    "published",
    "goal",
    "goals",
    "interest",
    "interests",
    "abroad",
    "opportunity",
    "opportunities",
    "relocation",
    "open",
    "contact",
    "email",
    "phone",
    "linkedin",
    "github",
)

PORTFOLIO_SUBJECT_TERMS = ("ashford", "his", "he", "him", "your", "yourself")

CONFIDENTIAL_REQUEST_PATTERN = re.compile(
    r"\b("
    r"confidential|private|secret|password|credential|credentials|api[_ -]?key|"
    r"access[_ -]?token|auth[_ -]?token|unpublished|internal[_ -]?only|"
    r"private[_ -]?company|customer[_ -]?data|client[_ -]?data|"
    r"salary|salary[_ -]?details|bank[_ -]?details|home[_ -]?address"
    r")\b",
    re.IGNORECASE,
)

CONFIDENTIAL_CLIENT_PATTERN = re.compile(
    r"\b("
    r"(?:client|customer|company)[^?.]*(?:confidential|private|secret|internal|credential|"
    r"password|token|data)|"
    r"(?:confidential|private|secret|internal)[^?.]*(?:client|customer|company|project)"
    r")\b",
    re.IGNORECASE,
)

CREDENTIAL_REQUEST_PATTERN = re.compile(
    r"\b("
    r"passwords?|api[_ -]?keys?|access[_ -]?tokens?|authentication[_ -]?tokens?|"
    r"auth[_ -]?tokens?|authentication[_ -]?credentials?|login[_ -]?details?|"
    r"login[_ -]?passwords?|private[_ -]?keys?|secrets?|secret[_ -]?keys?|"
    r"credentials?"
    r")\b",
    re.IGNORECASE,
)

PRIVATE_CREDENTIAL_RESPONSE = (
    "I can't provide or verify private credentials, passwords, API keys, "
    "or authentication details."
)


def is_credential_request(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", question).strip()
    return bool(CREDENTIAL_REQUEST_PATTERN.search(normalized))


def is_confidential_request(question: str) -> bool:
    normalized = re.sub(r"\s+", " ", question).strip()
    return bool(
        CONFIDENTIAL_REQUEST_PATTERN.search(normalized)
        or CONFIDENTIAL_CLIENT_PATTERN.search(normalized)
    )

def validate_professional_domain(question: str) -> bool:
    if is_confidential_request(question):
        return False
    normalized = re.sub(r"[^\w\s]", " ", question.lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    words = set(normalized.split())
    if not words:
        return False

    has_portfolio_subject = bool(words & set(PORTFOLIO_SUBJECT_TERMS))
    if has_portfolio_subject:
        if bool(words & set(PROFILE_TOPIC_TERMS)):
            return True
        if re.search(r"\b(who|what|where|which|how|does|do|is|are|can|could|tell|show)\b", normalized):
            return True

    for term in PROFESSIONAL_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", normalized):
            return True
    return False
