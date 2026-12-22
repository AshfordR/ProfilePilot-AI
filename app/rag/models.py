from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    document: str
    page: int | None
    checksum: str
    chunk_id: str


@dataclass(frozen=True)
class SearchResult:
    text: str
    document: str
    page: int | None
    score: float
