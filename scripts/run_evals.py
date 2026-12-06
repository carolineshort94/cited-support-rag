"""Run the eval set through answer_question(), print a score table, and compare versions.

    python -m scripts.run_evals --version v1             # full run, writes data/eval/results/v1.json
    python -m scripts.run_evals --version v1 --runs 3    # repeat each question; flags flaky ones
    python -m scripts.run_evals --compare                # one row per saved version
    python -m scripts.run_evals --calibrate              # probe distances only, no LLM: pick MAX_DISTANCE
"""

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from google import genai

from cited_support_rag.config import Settings
from cited_support_rag.db import connect
from cited_support_rag.llm import GeminiLLM, LLMClient
from cited_support_rag.pipeline import Retriever, answer_question
from cited_support_rag.prompts import SYSTEM_PROMPT
from cited_support_rag.retrieval import WeaviateRetriever, resolve_version
from cited_support_rag.schemas import AskRequest, AskResponse
from scripts.recording import RecordingLLM, RecordingRetriever, source_key

QUESTIONS = Path("data/eval/questions.yaml")
RESULTS_DIR = Path("data/eval/results")
VERSION_RE = re.compile(r"^[A-Za-z0-9_.-]+$")   # becomes a file name


def score(q: dict, r: AskResponse, steps: dict) -> dict:
    """Compare one response and its recorded steps with the expected behavior. Pure."""
    reasons = q.get("expected_reason")
    reasons = [reasons] if isinstance(reasons, str) else (reasons or [])
    got_reason = r.abstain_reason.value if r.abstain_reason else None
    behavior_ok = r.abstained == (q["expect"] == "abstain") and (not reasons or got_reason in reasons)

    expected = set(q.get("expected_sources", []))
    retrieved = set(steps["searches"][-1]["sources"]) if steps["searches"] else set()
    retrieval_hit = bool(retrieved & expected) if expected and steps["searches"] else None

    cited = {source_key(c.doc, c.section) for c in r.citations}
    needs_citation = q["expect"] == "answer" or got_reason == "version_conflict"
    citation_hit = bool(cited & expected) if expected and needs_citation else None
    precision = len(cited & expected) / len(cited) if cited and expected else None
    content_ok = (all(s.lower() in r.answer.lower() for s in q.get("must_include", []))
                  if q["expect"] == "answer" else None)

    passed = behavior_ok and citation_hit is not False and content_ok is not False
    return {"id": q["id"], "category": q["category"], "expect": q["expect"],
            "got": f"abstain/{got_reason}" if r.abstained else "answer",
            "retrieval_hit": retrieval_hit, "citation_hit": citation_hit,
            "citation_precision": precision, "content_ok": content_ok, "pass": passed,
            "llm_calls": len(steps["llm_replies"]), "answer": r.answer, "steps": steps}


def run_one(q: dict, retriever: Retriever, llm: LLMClient, s: Settings) -> dict:
    rec_retriever, rec_llm = RecordingRetriever(retriever), RecordingLLM(llm)
    r = answer_question(AskRequest(question=q["question"]), rec_retriever, rec_llm, s)
    steps = {"unknown_codes": rec_retriever.unknown_codes, "distance": rec_retriever.distance,
             "searches": rec_retriever.searches, "llm_replies": rec_llm.replies}
    return score(q, r, steps)


def metrics(rows: list[dict]) -> dict:
    """Every number the summary and the comparison show, as (hits, total) or a mean. Pure."""
    def count(rs: list[dict], key: str = "pass") -> tuple[int, int]:
        scored = [r[key] for r in rs if r[key] is not None]
        return sum(scored), len(scored)

    answers = [r for r in rows if r["expect"] == "answer"]
    traps = [r for r in rows if r["category"].startswith("trap") and r["expect"] == "abstain"]
    precisions = [r["citation_precision"] for r in rows if r["citation_precision"] is not None]
    outcomes: dict[str, set[bool]] = {}
    for r in rows:
        outcomes.setdefault(r["id"], set()).add(r["pass"])
    return {
        "overall": count(rows), "answers": count(answers), "abstentions": count(traps),
        "false_abstain": (sum(r["got"] != "answer" for r in answers), len(answers)),
        "retrieval": count(rows, "retrieval_hit"),
        "precision": sum(precisions) / len(precisions) if precisions else None,
        "llm_calls": sum(r["llm_calls"] for r in rows) / len(rows),
        "flaky": sorted(qid for qid, seen in outcomes.items() if len(seen) > 1),
        "by_category": {c: count([r for r in rows if r["category"] == c])
                        for c in sorted({r["category"] for r in rows})},
    }


def ratio(pair: tuple[int, int]) -> str:
    return f"{pair[0]}/{pair[1]}"


def percent(pair: tuple[int, int]) -> str:
    return f"{pair[0] / pair[1]:.0%}" if pair[1] else "-"


def summarize(rows: list[dict]) -> str:
    m = metrics(rows)
    precision = f"{m['precision']:.2f}" if m["precision"] is not None else "-"
    by_category = " · ".join(f"{c} {ratio(p)}" for c, p in m["by_category"].items())
    return (f"Overall: {ratio(m['overall'])}   Answers: {ratio(m['answers'])}   "
            f"Abstentions: {ratio(m['abstentions'])}   False-abstain: {ratio(m['false_abstain'])}\n"
            f"Retrieval hit: {ratio(m['retrieval'])}   Citation precision: {precision}   "
            f"LLM calls/question: {m['llm_calls']:.2f}   Flaky: {', '.join(m['flaky']) or '-'}\n"
            f"By category: {by_category}")


def compare_table(results: list[dict]) -> str:
    """One row per saved version, oldest first. Rates are percents so different --runs compare."""
    header = (f"{'version':<12}{'runs':<6}{'model':<24}{'prompt':<10}{'pass':<7}{'answers':<9}"
              f"{'abstain':<9}{'retrieval':<11}{'cite_prec':<11}{'llm/q':<7}flaky")
    lines = [header]
    for res in sorted(results, key=lambda r: r["timestamp"]):
        m = metrics(res["rows"])
        precision = f"{m['precision']:.2f}" if m["precision"] is not None else "-"
        lines.append(f"{res['version']:<12}{res['runs']:<6}{res['model']:<24}{res['prompt_sha']:<10}"
                     f"{percent(m['overall']):<7}{percent(m['answers']):<9}{percent(m['abstentions']):<9}"
                     f"{percent(m['retrieval']):<11}{precision:<11}{m['llm_calls']:<7.2f}"
                     f"{', '.join(m['flaky']) or '-'}")
    return "\n".join(lines)


def load_results(directory: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in directory.glob("*.json")]


def mark(v: bool | None) -> str:
    return "-" if v is None else ("✓" if v else "✗")


def version_name(value: str) -> str:
    if not VERSION_RE.match(value):
        raise argparse.ArgumentTypeError("use letters, digits, '.', '_' or '-'")
    return value


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--version", type=version_name, help="name for this run's results file, e.g. v1")
    p.add_argument("--runs", type=int, default=1, help="times to ask each question")
    p.add_argument("--calibrate", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--delay", type=float, default=4.0, help="seconds between questions (free tier)")
    args = p.parse_args()

    if args.compare:
        print(compare_table(load_results(RESULTS_DIR)))
        return
    if not args.calibrate and not args.version:
        p.error("--version is required for a full run")

    s = Settings()
    questions = yaml.safe_load(QUESTIONS.read_text())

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
        print(f"{'run':<4}{'id':<5}{'category':<21}{'expect':<9}{'got':<30}ret  cite content pass")
        for run in range(1, args.runs + 1):
            for q in questions:
                r = run_one(q, retriever, llm, s) | {"run": run}
                rows.append(r)
                print(f"{run:<4}{r['id']:<5}{r['category']:<21}{r['expect']:<9}{r['got']:<30}"
                      f"{mark(r['retrieval_hit']):<5}{mark(r['citation_hit']):<5}"
                      f"{mark(r['content_ok']):<8}{'PASS' if r['pass'] else 'FAIL'}")
                time.sleep(args.delay)

    print(summarize(rows))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{args.version}.json").write_text(json.dumps({
        "version": args.version, "timestamp": datetime.now(timezone.utc).isoformat(),
        "runs": args.runs, "model": s.llm_model,
        "prompt_sha": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8],
        "alpha": s.hybrid_alpha, "top_k": s.top_k, "max_distance": s.max_distance, "rows": rows,
    }, indent=2))


if __name__ == "__main__":
    main()
