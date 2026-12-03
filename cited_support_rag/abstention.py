"""Fixed "I don't know" responses, and cross-version conflict candidates."""

from cited_support_rag.schemas import AbstainReason, AskResponse, RetrievedChunk

# templates, not LLM output, so refusals are predictable
ABSTAIN_MESSAGES = {
    AbstainReason.unknown_error_code: (
        "I couldn't find error code {codes} anywhere in the Boxwell docs, so I won't guess "
        "at a fix. Check the code for typos, or contact support with the full error response."),
    AbstainReason.low_relevance: (
        "I couldn't find anything in the Boxwell docs that answers this. I'd rather not guess."),
    AbstainReason.not_in_sources: (
        "The docs I found don't answer this question, so I won't guess."),
    AbstainReason.citation_check_failed: (
        "I couldn't produce an answer I can back with sources, so I won't guess."),
    AbstainReason.llm_refused: "I can't help with that request.",
}


def abstain(reason: AbstainReason, version_used: str, **fmt: str) -> AskResponse:
    return AskResponse(
        answer=ABSTAIN_MESSAGES[reason].format(**fmt),
        citations=[],
        abstained=True,
        abstain_reason=reason,
        version_used=version_used,
    )


def find_conflict_candidates(chunks: list[RetrievedChunk]) -> list[str]:
    """Topics documented by two or more API versions ("all" doesn't count).
    Only candidates: the LLM decides whether they actually disagree."""
    versions_by_topic: dict[str, set[str]] = {}
    for rc in chunks:
        versions_by_topic.setdefault(rc.chunk.topic, set()).add(rc.chunk.api_version)
    return sorted(t for t, vs in versions_by_topic.items() if len(vs - {"all"}) >= 2)
