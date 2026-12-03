"""answer_question(): the /ask flow, gate by gate. Each gate returns early."""

from typing import Protocol

from pydantic import ValidationError

from cited_support_rag.abstention import abstain, find_conflict_candidates
from cited_support_rag.citations import CitationError, parse_llm_answer, renumber, validate_citations
from cited_support_rag.config import Settings
from cited_support_rag.llm import LLMClient, LLMRefusal
from cited_support_rag.prompts import SYSTEM_PROMPT, build_user_message, label_sources, version_note
from cited_support_rag.retrieval import ResolvedVersion, resolve_version
from cited_support_rag.schemas import (AbstainReason, AskRequest, AskResponse, Citation,
                                       LLMAnswer, RetrievedChunk)


class Retriever(Protocol):
    """Only what the pipeline needs, so tests can pass a small fake."""
    def unknown_error_codes(self, question: str) -> list[str]: ...
    def probe_distance(self, question: str, versions: tuple[str, ...]) -> float | None: ...
    def hybrid(self, question: str, versions: tuple[str, ...] | None) -> list[RetrievedChunk]: ...


def answer_question(req: AskRequest, retriever: Retriever, llm: LLMClient, s: Settings) -> AskResponse:
    rv = resolve_version(req.question, req.api_version, s.latest_version)
    version_used = "+".join(rv.versions)

    # Gate 1: an error code the docs never mention. No retrieval, no LLM call.
    codes = retriever.unknown_error_codes(req.question)
    if codes:
        return abstain(AbstainReason.unknown_error_code, version_used, codes=", ".join(codes))

    # Gate 2: nothing in the docs is close enough.
    distance = retriever.probe_distance(req.question, rv.versions)
    if distance is None or distance > s.max_distance:
        return abstain(AbstainReason.low_relevance, version_used)

    # Gate 3: version defaulted and several versions cover the same topic -> ask the LLM to judge.
    chunks, conflict_topics = gather_sources(req.question, rv, retriever)
    if not chunks:
        return abstain(AbstainReason.low_relevance, version_used)

    labeled = label_sources(chunks)
    user = build_user_message(req.question, labeled, version_note(rv), conflict_topics)

    # Gates 4-7: the LLM's own judgments, then the citation check.
    try:
        checked = generate_checked_answer(llm, user, labeled)
    except LLMRefusal:
        return abstain(AbstainReason.llm_refused, version_used)
    if checked is None:
        return abstain(AbstainReason.citation_check_failed, version_used)

    ans, citations = checked
    if not ans.answerable:
        return abstain(AbstainReason.not_in_sources, version_used)
    if ans.conflict:
        return AskResponse(
            answer=renumber(ans.answer), citations=citations, abstained=True,
            abstain_reason=AbstainReason.version_conflict,
            version_used="+".join(sorted({c.version for c in citations} - {"all"})),
        )
    return AskResponse(answer=renumber(ans.answer), citations=citations,
                       abstained=False, version_used=version_used)


def gather_sources(question: str, rv: ResolvedVersion,
                   retriever: Retriever) -> tuple[list[RetrievedChunk], list[str]]:
    """Version-filtered hybrid search. When the version was only defaulted, search all
    versions first: if they overlap on a topic, keep those sources so a conflict can be seen."""
    if rv.explicit:
        return retriever.hybrid(question, rv.versions), []
    unfiltered = retriever.hybrid(question, None)
    topics = find_conflict_candidates(unfiltered)
    if topics:
        return unfiltered, topics
    return retriever.hybrid(question, rv.versions), []


def generate_checked_answer(llm: LLMClient, user: str, labeled: dict[str, RetrievedChunk]
                            ) -> tuple[LLMAnswer, list[Citation]] | None:
    """Call the LLM, validate, retry once with the error. None if both attempts fail."""
    for _ in range(2):
        raw = llm.generate(SYSTEM_PROMPT, user)
        try:
            ans = parse_llm_answer(raw)
            return ans, validate_citations(ans, labeled)
        except (ValidationError, CitationError) as e:
            user += f"\n\nYour previous reply was rejected: {e}. Reply again following the rules exactly."
    return None
