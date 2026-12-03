"""Run the eval set through answer_question() and print a score table.

    python -m scripts.run_evals                # full run
    python -m scripts.run_evals --calibrate    # probe distances only, no LLM: pick MAX_DISTANCE
    python -m scripts.run_evals --only trap    # filter by category prefix
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from google import genai

from cited_support_rag.config import Settings
from cited_support_rag.db import connect
from cited_support_rag.llm import GeminiLLM
from cited_support_rag.pipeline import answer_question
from cited_support_rag.retrieval import WeaviateRetriever, resolve_version
from cited_support_rag.schemas import AskRequest, AskResponse

QUESTIONS = Path("data/eval/questions.yaml")
RESULTS = Path("data/eval/results.json")


def score(q: dict, r: AskResponse) -> dict:
    """Compare one response with its expected behavior. Pure."""
    reasons = q.get("expected_reason")
    reasons = [reasons] if isinstance(reasons, str) else (reasons or [])
    got_reason = r.abstain_reason.value if r.abstain_reason else None
    behavior_ok = r.abstained == (q["expect"] == "abstain") and (not reasons or got_reason in reasons)

    expected = set(q.get("expected_sources", []))
    cited = {f"{c.doc}#{c.section}" for c in r.citations}
    needs_citation = q["expect"] == "answer" or got_reason == "version_conflict"
    citation_hit = bool(cited & expected) if expected and needs_citation else None
    precision = len(cited & expected) / len(cited) if cited and expected else None
    content_ok = (all(s.lower() in r.answer.lower() for s in q.get("must_include", []))
                  if q["expect"] == "answer" else None)

    passed = behavior_ok and citation_hit is not False and content_ok is not False
    return {"id": q["id"], "category": q["category"], "expect": q["expect"],
            "got": f"abstain/{got_reason}" if r.abstained else "answer",
            "citation_hit": citation_hit, "citation_precision": precision,
            "content_ok": content_ok, "pass": passed, "answer": r.answer}


def summarize(rows: list[dict]) -> str:
    def rate(rs: list[dict]) -> str:
        return f"{sum(r['pass'] for r in rs)}/{len(rs)}"
    answers = [r for r in rows if r["expect"] == "answer"]
    traps = [r for r in rows if r["category"].startswith("trap") and r["expect"] == "abstain"]
    false_abstain = sum(r["got"] != "answer" for r in answers)
    precisions = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    precision = f"{sum(precisions) / len(precisions):.2f}" if precisions else "-"
    categories = sorted({r["category"] for r in rows})
    by_category = " · ".join(f"{c} {rate([r for r in rows if r['category'] == c])}" for c in categories)
    return (f"Overall: {rate(rows)}   Answers: {rate(answers)}   Abstentions: {rate(traps)}   "
            f"False-abstain: {false_abstain}/{len(answers)}   Citation precision: {precision}\n"
            f"By category: {by_category}")


def mark(v: bool | None) -> str:
    return "-" if v is None else ("✓" if v else "✗")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--only", default="")
    p.add_argument("--delay", type=float, default=4.0, help="seconds between questions (free tier)")
    p.add_argument("--min-score", type=float, default=0.0)
    args = p.parse_args()

    s = Settings()
    questions = [q for q in yaml.safe_load(QUESTIONS.read_text()) if q["category"].startswith(args.only)]

    with connect(s) as client:
        retriever = WeaviateRetriever(client.collections.get(s.collection), s.top_k, s.hybrid_alpha)
        if args.calibrate:
            print(f"{'id':<5}{'expect':<9}distance   (MAX_DISTANCE now {s.max_distance})")
            for q in questions:
                rv = resolve_version(q["question"], None, s.latest_version)
                print(f"{q['id']:<5}{q['expect']:<9}{retriever.probe_distance(q['question'], rv.versions)}")
            return

        llm = GeminiLLM(genai.Client(api_key=s.gemini_api_key), s.llm_model)
        rows = []
        print(f"{'id':<5}{'category':<21}{'expect':<9}{'got':<30}cite content pass")
        for q in questions:
            r = score(q, answer_question(AskRequest(question=q["question"]), retriever, llm, s))
            rows.append(r)
            print(f"{r['id']:<5}{r['category']:<21}{r['expect']:<9}{r['got']:<30}"
                  f"{mark(r['citation_hit']):<5}{mark(r['content_ok']):<8}{'PASS' if r['pass'] else 'FAIL'}")
            time.sleep(args.delay)

    print(summarize(rows))
    RESULTS.write_text(json.dumps({
        "timestamp": datetime.now(timezone.utc).isoformat(), "model": s.llm_model,
        "alpha": s.hybrid_alpha, "top_k": s.top_k, "max_distance": s.max_distance, "rows": rows,
    }, indent=2))
    if sum(r["pass"] for r in rows) / len(rows) < args.min_score:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
