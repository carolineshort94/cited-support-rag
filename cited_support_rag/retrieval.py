"""Which API version a question is about, and the Weaviate queries."""

import re
from dataclasses import dataclass
from datetime import datetime

from weaviate.classes.query import Filter, HybridFusion, MetadataQuery
from weaviate.collections import Collection
from weaviate.exceptions import WeaviateBaseError

from cited_support_rag.chunker import ERROR_CODE_RE
from cited_support_rag.schemas import Chunk, RetrievedChunk

# needs "v", "version" or "api" before the digit, so "BXW-401" and "HTTP 2" don't count
VERSION_RE = re.compile(r"\b(?:v|version\s*|api\s*v?)([12])(?:\.\d)?\b", re.IGNORECASE)


class RetrievalError(Exception):
    """Weaviate (or the Gemini embedding call behind it) failed."""


@dataclass(frozen=True)
class ResolvedVersion:
    versions: tuple[str, ...]   # ("v2",), or ("v1", "v2") when the question names both
    source: str                 # "request" | "question" | "default"

    @property
    def explicit(self) -> bool:
        return self.source != "default"


def resolve_version(question: str, requested: str | None, latest: str) -> ResolvedVersion:
    """Request field, then a version named in the question, then the latest."""
    if requested:
        return ResolvedVersion((requested,), "request")
    found = sorted({f"v{m.group(1)}" for m in VERSION_RE.finditer(question)})
    if found:
        return ResolvedVersion(tuple(found), "question")
    return ResolvedVersion((latest,), "default")


def error_codes_in(question: str) -> list[str]:
    return sorted(set(ERROR_CODE_RE.findall(question.upper())))


def version_filter(versions: tuple[str, ...]) -> Filter:
    # chunks for the requested version(s), plus docs that apply to every version
    return Filter.by_property("api_version").contains_any([*versions, "all"])


def to_chunk(props: dict) -> Chunk:
    props = dict(props)
    if isinstance(props["effective_date"], datetime):
        props["effective_date"] = props["effective_date"].date()
    return Chunk(**props)


class WeaviateRetriever:
    """The three queries the /ask pipeline needs, over one Weaviate collection."""

    def __init__(self, collection: Collection, top_k: int, alpha: float):
        self.collection = collection
        self.top_k = top_k
        self.alpha = alpha

    def unknown_error_codes(self, question: str) -> list[str]:
        """Codes named in the question that no chunk contains. Not version-filtered."""
        try:
            return [
                code for code in error_codes_in(question)
                if not self.collection.query.fetch_objects(
                    filters=Filter.by_property("error_codes").contains_any([code]), limit=1,
                ).objects
            ]
        except WeaviateBaseError as e:
            raise RetrievalError(str(e)) from e

    def probe_distance(self, question: str, versions: tuple[str, ...]) -> float | None:
        """Cosine distance of the single closest chunk (0 = identical). Hybrid scores are
        normalized per query, so they can't say "nothing is relevant"; this can."""
        try:
            res = self.collection.query.near_text(
                query=question, filters=version_filter(versions), limit=1,
                return_metadata=MetadataQuery(distance=True),
            )
        except WeaviateBaseError as e:
            raise RetrievalError(str(e)) from e
        return res.objects[0].metadata.distance if res.objects else None

    def hybrid(self, question: str, versions: tuple[str, ...] | None) -> list[RetrievedChunk]:
        """BM25 + vector, top_k results. versions=None searches every version."""
        try:
            res = self.collection.query.hybrid(
                query=question,
                alpha=self.alpha,
                fusion_type=HybridFusion.RELATIVE_SCORE,
                query_properties=["text", "section^2"],   # boost heading matches
                filters=version_filter(versions) if versions else None,
                limit=self.top_k,
                return_metadata=MetadataQuery(score=True),
            )
        except WeaviateBaseError as e:
            raise RetrievalError(str(e)) from e
        return [RetrievedChunk(chunk=to_chunk(o.properties), score=o.metadata.score)
                for o in res.objects]

    def count(self) -> int:
        try:
            return self.collection.aggregate.over_all(total_count=True).total_count
        except WeaviateBaseError as e:
            raise RetrievalError(str(e)) from e
