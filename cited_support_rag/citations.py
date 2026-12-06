"""Parse the LLM's JSON and check every citation against the sources it was given."""

import re

from cited_support_rag.schemas import Chunk, Citation, LLMAnswer

MARKER_RE = re.compile(r"\[(S\d+)\]")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?!\[)")   # "Text. [S1]" stays one sentence
MIN_SENTENCE_CHARS = 20   # shorter fragments ("Yes.") don't need their own citation


class CitationError(ValueError):
    """The answer's citations don't hold up. The message is sent back to the LLM on retry."""


def parse_llm_answer(raw: str) -> LLMAnswer:
    """Raises pydantic.ValidationError on bad JSON or a wrong shape."""
    raw = raw.strip()
    if raw.startswith("```"):   # tolerate ```json fences
        raw = raw.strip("`").removeprefix("json").strip()
    return LLMAnswer.model_validate_json(raw)


def validate_citations(ans: LLMAnswer, allowed: dict[str, Chunk]) -> list[Citation]:
    """Return the real Citation objects, or raise CitationError."""
    if not ans.answerable:
        return []   # abstaining needs no citations

    markers = MARKER_RE.findall(ans.answer)
    if not markers:
        raise CitationError("answer has no citation markers")
    unknown = set(markers) - allowed.keys()
    if unknown:
        raise CitationError(f"cites sources that were not provided: {sorted(unknown)}")
    if set(ans.cited_sources) != set(markers):
        raise CitationError("cited_sources does not match the markers in the answer")
    for sentence in SENTENCE_END_RE.split(ans.answer.strip()):
        if sentence.endswith("?"):
            continue   # a question back to the user ("Which version?") is not a claim
        if len(sentence) > MIN_SENTENCE_CHARS and not MARKER_RE.search(sentence):
            raise CitationError(f"uncited sentence: {sentence[:60]!r}")

    labels = list(dict.fromkeys(markers))   # first-mention order, no duplicates
    return [to_citation(allowed[label]) for label in labels]


def to_citation(c: Chunk) -> Citation:
    return Citation(doc=c.doc_id, section=c.section, version=c.api_version,
                    effective_date=c.effective_date, chunk_id=c.chunk_id)


def renumber(answer: str) -> str:
    """[S3] ... [S1] -> [1] ... [2], matching the order of the citations list."""
    labels = list(dict.fromkeys(MARKER_RE.findall(answer)))
    number = {label: i for i, label in enumerate(labels, start=1)}
    return MARKER_RE.sub(lambda m: f"[{number[m.group(1)]}]", answer)
