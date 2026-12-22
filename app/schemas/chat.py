from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)


class ChatSource(BaseModel):
    source_id: str
    document: str
    page: int | None = None
    excerpt: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    sources: list[ChatSource]
