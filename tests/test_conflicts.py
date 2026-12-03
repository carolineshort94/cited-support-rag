from cited_support_rag.abstention import find_conflict_candidates
from tests.fakes import make_chunk


def test_same_topic_in_two_versions_is_a_candidate():
    chunks = [make_chunk("Rate limits", "v1"), make_chunk("Rate limits", "v2")]
    assert find_conflict_candidates(chunks) == ["rate-limits"]


def test_version_all_does_not_count():
    chunks = [make_chunk("Rate limits", "v1"), make_chunk("Rate limits", "all")]
    assert find_conflict_candidates(chunks) == []


def test_different_topics_are_not_candidates():
    chunks = [make_chunk("Rate limits", "v1"), make_chunk("Webhooks", "v2")]
    assert find_conflict_candidates(chunks) == []
