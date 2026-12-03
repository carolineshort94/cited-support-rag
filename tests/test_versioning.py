import pytest

from cited_support_rag.retrieval import error_codes_in, resolve_version


def test_request_field_beats_question():
    rv = resolve_version("In v1, how do I batch labels?", "v2", "v2")
    assert rv.versions == ("v2",) and rv.source == "request" and rv.explicit


@pytest.mark.parametrize("question, expected", [
    ("In v1, how do I batch labels?", ("v1",)),
    ("What changed in version 2?", ("v2",)),
    ("Is this in API v1.1?", ("v1",)),
    ("How do v1 and v2 differ for labels?", ("v1", "v2")),
])
def test_version_named_in_question(question, expected):
    rv = resolve_version(question, None, "v2")
    assert rv.versions == expected and rv.explicit


@pytest.mark.parametrize("question", ["What's the rate limit?", "I get BXW-401", "Is HTTP 2 supported?"])
def test_defaults_to_latest_and_is_not_explicit(question):
    rv = resolve_version(question, None, "v2")
    assert rv.versions == ("v2",) and not rv.explicit


def test_error_codes_found_case_insensitively():
    assert error_codes_in("what is bxw-418 and BXW-429?") == ["BXW-418", "BXW-429"]
