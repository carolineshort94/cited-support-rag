"""/ask end to end through FastAPI, with fakes in place of Weaviate and Gemini. One test per gate."""

import json

import pytest
from fastapi.testclient import TestClient

from cited_support_rag.config import Settings
from cited_support_rag.llm import LLMError, LLMRefusal
from cited_support_rag.main import app, get_llm, get_retriever, get_settings
from cited_support_rag.retrieval import RetrievalError
from tests.fakes import FakeLLM, FakeRetriever, make_chunk

SETTINGS = Settings(GEMINI_API_KEY="test", _env_file=None)


def reply(answer: str, cited: list[str], answerable: bool = True, conflict: bool = False) -> str:
    return json.dumps({"answerable": answerable, "conflict": conflict,
                       "answer": answer, "cited_sources": cited})


@pytest.fixture
def setup():
    """Returns a function that wires a fake retriever + LLM into the app and gives a client."""
    def _setup(retriever: FakeRetriever, llm: FakeLLM) -> TestClient:
        app.dependency_overrides = {
            get_settings: lambda: SETTINGS,
            get_retriever: lambda: retriever,
            get_llm: lambda: llm,
        }
        return TestClient(app)   # no `with`: the real lifespan (Weaviate, Gemini) never runs
    yield _setup
    app.dependency_overrides = {}


def ask(client: TestClient, question: str):
    return client.post("/ask", json={"question": question})


def test_valid_answer_returns_citations(setup):
    llm = FakeLLM(reply("Use POST /labels [S1].", ["S1"]))
    r = ask(setup(FakeRetriever([make_chunk("Create a label")]), llm), "How do I create a label?")
    body = r.json()
    assert r.status_code == 200 and not body["abstained"]
    assert body["answer"] == "Use POST /labels [1]."
    assert body["citations"][0]["section"] == "Create a label"


def test_unknown_error_code_abstains_without_calling_llm(setup):
    llm = FakeLLM()
    r = ask(setup(FakeRetriever([make_chunk("x")], known_codes={"BXW-429"}), llm), "What is BXW-418?")
    assert r.json()["abstain_reason"] == "unknown_error_code"
    assert "BXW-418" in r.json()["answer"]
    assert llm.calls == []   # the cheap gate ran first: no cost, no risk


def test_low_relevance_abstains_without_calling_llm(setup):
    llm = FakeLLM()
    r = ask(setup(FakeRetriever([make_chunk("x")], distance=1.2), llm), "Do you ship pizza?")
    assert r.json()["abstain_reason"] == "low_relevance"
    assert llm.calls == []


def test_defaulted_version_with_overlap_sends_conflict_check(setup):
    chunks = [make_chunk("Rate limits", "v1"), make_chunk("Rate limits", "v2")]
    llm = FakeLLM(reply("v1 allows 60 per minute [S1]. v2 allows 120 per minute [S2].",
                        ["S1", "S2"], conflict=True))
    r = ask(setup(FakeRetriever(chunks), llm), "What's the rate limit?")
    assert r.json()["abstain_reason"] == "version_conflict"
    assert r.json()["version_used"] == "v1+v2"
    assert "<conflict_check>" in llm.calls[0][1]


def test_explicit_version_filters_out_other_versions(setup):
    chunks = [make_chunk("Rate limits", "v1", body="60 per minute"),
              make_chunk("Rate limits", "v2", body="120 per minute")]
    llm = FakeLLM(reply("60 requests per minute [S1].", ["S1"]))
    r = ask(setup(FakeRetriever(chunks), llm), "What's the rate limit in v1?")
    assert not r.json()["abstained"]
    assert "120 per minute" not in llm.calls[0][1]


def test_llm_says_not_in_sources(setup):
    llm = FakeLLM(reply("The docs don't mention insurance.", [], answerable=False))
    r = ask(setup(FakeRetriever([make_chunk("Get rates")]), llm), "Do you offer insurance?")
    assert r.json()["abstain_reason"] == "not_in_sources"


def test_hallucinated_citation_is_retried_then_abstains(setup):
    llm = FakeLLM(reply("Use POST /labels [S9].", ["S9"]), reply("Use POST /labels [S7].", ["S7"]))
    r = ask(setup(FakeRetriever([make_chunk("Create a label")]), llm), "How do I create a label?")
    assert r.json()["abstain_reason"] == "citation_check_failed"
    assert len(llm.calls) == 2 and "previous reply was rejected" in llm.calls[1][1]


def test_retry_can_recover(setup):
    llm = FakeLLM("not json", reply("Use POST /labels [S1].", ["S1"]))
    r = ask(setup(FakeRetriever([make_chunk("Create a label")]), llm), "How do I create a label?")
    assert not r.json()["abstained"]


class RaisingLLM:
    def __init__(self, exc: Exception):
        self.exc = exc

    def generate(self, system: str, user: str) -> str:
        raise self.exc


def test_llm_refusal_abstains(setup):
    r = ask(setup(FakeRetriever([make_chunk("x")]), RaisingLLM(LLMRefusal("blocked"))), "How do I x?")
    assert r.status_code == 200 and r.json()["abstain_reason"] == "llm_refused"


def test_llm_error_returns_502(setup):
    r = ask(setup(FakeRetriever([make_chunk("x")]), RaisingLLM(LLMError("down"))), "How do I x?")
    assert r.status_code == 502 and r.json()["error"] == "llm_unavailable"


class DownRetriever(FakeRetriever):
    def unknown_error_codes(self, question: str) -> list[str]:
        raise RetrievalError("connection refused")


def test_weaviate_down_returns_503(setup):
    r = ask(setup(DownRetriever([]), FakeLLM()), "How do I create a label?")
    assert r.status_code == 503 and r.json()["error"] == "retrieval_unavailable"


def test_blank_question_is_422(setup):
    client = setup(FakeRetriever([]), FakeLLM())
    assert ask(client, "   ").status_code == 422
