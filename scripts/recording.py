"""Wrappers that record what each pipeline step saw, so an eval row keeps the whole run.

They implement the same protocols as the real retriever and LLM, so answer_question()
runs unchanged: the eval passes the wrapped collaborators in.
"""

from cited_support_rag.llm import LLMClient
from cited_support_rag.pipeline import Retriever
from cited_support_rag.schemas import Chunk


def source_key(doc: str, section: str) -> str:
    """'doc_id#Section', the format of expected_sources in questions.yaml."""
    return f"{doc}#{section}"


class RecordingRetriever:
    def __init__(self, inner: Retriever):
        self.inner = inner
        self.unknown_codes: list[str] = []
        self.distance: float | None = None
        self.searches: list[dict] = []   # in call order; the last one is what the LLM saw

    def unknown_error_codes(self, question: str) -> list[str]:
        self.unknown_codes = self.inner.unknown_error_codes(question)
        return self.unknown_codes

    def probe_distance(self, question: str, versions: tuple[str, ...]) -> float | None:
        self.distance = self.inner.probe_distance(question, versions)
        return self.distance

    def hybrid(self, question: str, versions: tuple[str, ...] | None) -> list[Chunk]:
        chunks = self.inner.hybrid(question, versions)
        self.searches.append({"versions": list(versions) if versions else None,
                              "sources": [source_key(c.doc_id, c.section) for c in chunks]})
        return chunks


class RecordingLLM:
    def __init__(self, inner: LLMClient):
        self.inner = inner
        self.replies: list[str] = []   # one per attempt, so a citation retry shows as two

    def generate(self, system: str, user: str) -> str:
        reply = self.inner.generate(system, user)
        self.replies.append(reply)
        return reply
