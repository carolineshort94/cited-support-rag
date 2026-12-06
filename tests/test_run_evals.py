"""The eval script's recording, scoring and comparison, with fakes in place of Weaviate and Gemini."""

import json

from cited_support_rag.config import Settings
from scripts.run_evals import compare_table, metrics, run_one
from tests.fakes import FakeLLM, FakeRetriever, make_chunk

SETTINGS = Settings(GEMINI_API_KEY="test", _env_file=None)
QUESTION = {"id": "q01", "question": "How do I create a label?", "expect": "answer",
            "expected_sources": ["api-reference#Create a label"], "category": "easy"}


def reply(answer: str, cited: list[str]) -> str:
    return json.dumps({"answerable": True, "conflict": False, "answer": answer, "cited_sources": cited})


def row(qid: str, passed: bool, expect: str = "answer", category: str = "easy") -> dict:
    return {"id": qid, "category": category, "expect": expect, "pass": passed,
            "got": "answer" if expect == "answer" else "abstain/not_in_sources",
            "retrieval_hit": True, "citation_precision": 1.0, "llm_calls": 1}


def test_run_records_every_step():
    retriever = FakeRetriever([make_chunk("Create a label")], distance=0.3)
    r = run_one(QUESTION, retriever, FakeLLM(reply("Use POST /labels [S1].", ["S1"])), SETTINGS)
    assert r["steps"]["distance"] == 0.3
    assert r["steps"]["searches"][-1]["sources"] == ["api-reference#Create a label"]
    assert r["retrieval_hit"] and r["citation_hit"] and r["pass"]


def test_citation_retry_shows_as_two_llm_calls():
    llm = FakeLLM(reply("Use POST /labels.", []), reply("Use POST /labels [S1].", ["S1"]))
    r = run_one(QUESTION, FakeRetriever([make_chunk("Create a label")]), llm, SETTINGS)
    assert r["llm_calls"] == 2 and len(r["steps"]["llm_replies"]) == 2


def test_retrieval_miss_is_scored_apart_from_the_answer():
    llm = FakeLLM(reply("Use POST /labels [S1].", ["S1"]))
    r = run_one(QUESTION, FakeRetriever([make_chunk("Rate limits")]), llm, SETTINGS)
    assert r["retrieval_hit"] is False


def test_gate_that_stops_before_retrieval_has_no_retrieval_score():
    q = QUESTION | {"question": "What is BXW-999?"}
    r = run_one(q, FakeRetriever([make_chunk("Create a label")]), FakeLLM(), SETTINGS)
    assert r["retrieval_hit"] is None and r["llm_calls"] == 0


def test_question_that_both_passes_and_fails_across_runs_is_flaky():
    m = metrics([row("q01", True), row("q01", False), row("q02", True), row("q02", True)])
    assert m["flaky"] == ["q01"] and m["overall"] == (3, 4)


def test_compare_lists_versions_oldest_first():
    def result(version: str, timestamp: str, passed: bool) -> dict:
        return {"version": version, "timestamp": timestamp, "runs": 1, "model": "m",
                "prompt_sha": "abc", "rows": [row("q01", passed)]}
    table = compare_table([result("v2", "2026-12-06", False), result("v1", "2026-12-05", True)])
    lines = table.splitlines()
    assert lines[1].startswith("v1") and "100%" in lines[1]
    assert lines[2].startswith("v2") and "0%" in lines[2]
