import pytest
from pydantic import ValidationError

from cited_support_rag.citations import CitationError, parse_llm_answer, renumber, validate_citations
from cited_support_rag.schemas import LLMAnswer
from tests.fakes import make_chunk

ALLOWED = {"S1": make_chunk("Create a label"), "S2": make_chunk("Rate limits")}


def answer(text: str, cited: list[str], answerable: bool = True) -> LLMAnswer:
    return LLMAnswer(answerable=answerable, conflict=False, answer=text, cited_sources=cited)


def test_valid_answer_builds_citations_in_first_mention_order():
    citations = validate_citations(answer("Limit is 120 per minute [S2]. Use POST /labels [S1].",
                                          ["S1", "S2"]), ALLOWED)
    assert [c.section for c in citations] == ["Rate limits", "Create a label"]


def test_marker_after_the_period_counts():
    assert validate_citations(answer("Use POST /labels to create one. [S1]", ["S1"]), ALLOWED)


@pytest.mark.parametrize("text, cited, error", [
    ("Use POST /labels to create one.", [], "no citation markers"),
    ("Use POST /labels [S9].", ["S9"], "not provided"),
    ("Use POST /labels [S1].", ["S1", "S2"], "does not match"),
    ("Use POST /labels [S1]. It also needs a shipment id first.", ["S1"], "uncited sentence"),
])
def test_bad_citations_are_rejected(text, cited, error):
    with pytest.raises(CitationError, match=error):
        validate_citations(answer(text, cited), ALLOWED)


def test_question_back_to_the_user_needs_no_citation():
    text = "v1 allows 60 per minute [S1]. v2 allows 120 [S2]. Which version are you using?"
    assert validate_citations(answer(text, ["S1", "S2"]), ALLOWED)


def test_unanswerable_needs_no_citations():
    assert validate_citations(answer("The docs don't cover insurance.", [], answerable=False), ALLOWED) == []


def test_fenced_json_is_tolerated():
    raw = '```json\n{"answerable": true, "conflict": false, "answer": "x [S1]", "cited_sources": ["S1"]}\n```'
    assert parse_llm_answer(raw).cited_sources == ["S1"]


def test_invalid_json_raises():
    with pytest.raises(ValidationError):
        parse_llm_answer("Sure! Here's the answer.")


def test_renumber_matches_citation_order():
    assert renumber("A [S3]. B [S1][S3].") == "A [1]. B [2][1]."
