"""In-memory stand-ins for Weaviate and Gemini, so tests need no Docker and no API key."""

from datetime import date

from cited_support_rag.retrieval import error_codes_in
from cited_support_rag.schemas import Chunk


def make_chunk(section: str, version: str = "v2", doc_id: str = "api-reference",
               body: str = "Some text.", error_codes: list[str] | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{section}", doc_id=doc_id, doc_title=doc_id,
        api_version=version, effective_date=date(2026, 3, 1),
        section=section, topic=section.lower().replace(" ", "-"),
        text=body, body=body, error_codes=error_codes or [],
    )


class FakeRetriever:
    def __init__(self, chunks: list[Chunk], known_codes: set[str] = frozenset(),
                 distance: float | None = 0.2):
        self.chunks = chunks
        self.known_codes = known_codes
        self.distance = distance

    def unknown_error_codes(self, question: str) -> list[str]:
        return [c for c in error_codes_in(question) if c not in self.known_codes]

    def probe_distance(self, question: str, versions: tuple[str, ...]) -> float | None:
        return self.distance

    def hybrid(self, question: str, versions: tuple[str, ...] | None) -> list[Chunk]:
        if versions is None:
            return self.chunks
        return [c for c in self.chunks if c.api_version in (*versions, "all")]


class FakeLLM:
    """Returns the queued replies in order and records every call."""
    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.replies.pop(0)
