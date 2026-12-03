from pathlib import Path

from cited_support_rag.chunker import chunk_doc, chunk_docs, make_chunk_id

DOCS = Path("data/docs")


def test_one_chunk_per_section():
    chunks = chunk_docs(DOCS)
    assert len(chunks) == 26


def test_front_matter_copied_to_every_chunk():
    for c in chunk_doc(DOCS / "release-notes-v1.0.md"):
        assert c.doc_id == "release-notes-v1.0"
        assert c.api_version == "v1"
        assert str(c.effective_date) == "2025-01-15"


def test_same_heading_gets_same_topic_across_docs():
    v1 = {c.topic for c in chunk_doc(DOCS / "release-notes-v1.0.md")}
    v2 = {c.topic for c in chunk_doc(DOCS / "api-reference.md")}
    assert "rate-limits" in v1 & v2


def test_error_codes_extracted():
    chunks = {c.section: c for c in chunk_doc(DOCS / "troubleshooting.md")}
    assert chunks["BXW-429 Too Many Requests"].error_codes == ["BXW-429"]
    assert all("BXW-418" not in c.error_codes for c in chunk_docs(DOCS))


def test_chunk_id_is_deterministic():
    assert make_chunk_id("api-reference", "Rate limits") == make_chunk_id("api-reference", "Rate limits")
    assert make_chunk_id("api-reference", "Rate limits") != make_chunk_id("release-notes-v1.0", "Rate limits")
