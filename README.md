# cited-support-rag

A support assistant for **Boxwell**, a fictional shipping-label API. It answers only from Boxwell's docs, cites every claim, and says "I don't know" (with a reason) when the docs don't support an answer or when API versions disagree.

FastAPI + Weaviate hybrid search + Gemini (free tier for both embeddings and generation), with a 15-question eval set built mostly from trap questions.

## How it works

```mermaid
flowchart LR
    subgraph Offline["Offline: ingest"]
        D[data/docs/*.md] --> C[chunker.py<br/>one chunk per H2]
        C --> L[scripts/ingest.py]
    end

    L --> W[(Weaviate<br/>+ Gemini embeddings)]

    subgraph Online["POST /ask"]
        Q[question] --> V[which API version?]
        V --> G1{unknown error code?}
        G1 -- no --> G2{anything relevant?}
        G2 -- yes --> R[hybrid search<br/>version-filtered]
        R <--> W
        R --> P[numbered sources S1..S5]
        P --> LLM[Gemini]
        LLM --> CV{citations valid?}
        CV -- yes --> A[answer + citations]
        G1 -- yes --> X[abstain + reason]
        G2 -- no --> X
        CV -- no, twice --> X
    end
```

1. **Version-aware retrieval.** Every chunk carries `api_version` and `effective_date` from its doc's front-matter. The version comes from the request, then from the question ("in v1"), then defaults to the latest. It's applied as a hard Weaviate filter, so a v1 question never sees v2 docs.
2. **Cheap gates before the LLM.** An error code the docs never mention, or a question with no close chunk (cosine distance above `MAX_DISTANCE`), abstains without calling the LLM.
3. **Conflicts.** When the user didn't name a version and the same topic is documented by v1 and v2, the LLM is asked to judge whether they actually disagree. If they do, the bot explains both sides with citations and asks which version you use.
4. **Citations are checked by code.** The LLM sees sources labelled `S1..S5` and must return JSON with inline `[S#]` markers. Code checks that every marker is a source it was actually given, and that every sentence is cited, then builds the `citations` list itself. If the check fails, it retries once, then abstains. **No validated source, no answer.**

Abstentions are normal `200` responses with an `abstain_reason`: `unknown_error_code`, `low_relevance`, `version_conflict`, `not_in_sources`, `citation_check_failed` or `llm_refused`. Only infrastructure failures are `5xx`.

## Quickstart

Needs Python 3.10+, Docker, and a free Gemini API key from [Google AI Studio](https://aistudio.google.com).

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # then paste your key into GEMINI_API_KEY
docker compose up -d              # Weaviate on localhost:8080
python -m scripts.ingest          # chunk the docs, embed them, load 26 chunks
uvicorn cited_support_rag.main:app --reload
```

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "In v1, how do I create 20 labels in one call?"}'
```

Interactive API docs are at `http://localhost:8000/docs`.

## Evaluation

```bash
python -m scripts.run_evals --calibrate              # probe distances only: pick MAX_DISTANCE between the clusters
python -m scripts.run_evals --version v1 --runs 3    # full run, writes data/eval/results/v1.json
python -m scripts.run_evals --compare                # one row per saved version, oldest first
```

The questions (`data/eval/questions.yaml`) cover 6 easy questions and 9 traps: wrong version (batch labels were removed in v2), stale docs (the rate limit went 100 → 60 in v1, and v2 is 120), unknown error codes (BXW-418, BXW-503) and questions the docs never answer.

Each row in the results file keeps the run's steps (unknown codes, probe distance, every search with the sources it returned, every raw LLM reply), so a failure can be traced without re-running it. Retrieval is scored on its own (did an expected source reach the LLM?), apart from the citations. `--runs` repeats each question; a question that both passes and fails is listed as flaky.

### Results

`v1` run on 2026-12-06: `gemini-3.5-flash-lite`, `alpha` 0.5, top 5, `MAX_DISTANCE` 0.55, each question asked twice (30 rows).

| Overall | Answers | Abstentions | False-abstain | Retrieval hit | Citation precision |
|---|---|---|---|---|---|
| 29/30 | 17/18 | 12/12 | 0/18 | 22/22 | 0.89 |

By category: easy 11/12 · wrong version 4/4 · stale doc 6/6 · unknown error code 4/4 · no answer 4/4.

**The one miss is a grader false negative.** In run 2, q01 answered "make a POST request to `/labels` with the required `shipment_id`", which is correct but doesn't contain the exact substring `POST /labels`. It's flagged as flaky.

**The relevance threshold didn't do the work.** The no-answer traps (q14, q15) had probe distances of about 0.36, against 0.21-0.32 for answerable questions, so both stayed under `MAX_DISTANCE` 0.55. The LLM caught them instead (`not_in_sources`). A threshold of about 0.34 would split this set, but the gap is too narrow to trust from 15 questions.

The questions were written by the same person who wrote the docs, and calibration uses the same set, so these numbers show the mechanisms work. They don't estimate real-world accuracy.

## Tests

```bash
pytest -q
```

39 unit tests, no Docker and no API key needed: the chunker, version detection, citation validation, conflict candidates, and `/ask` end to end through FastAPI with a fake retriever and a fake LLM (one test per gate, including "the LLM was never called" for the cheap gates).

## Layout

```
cited_support_rag/
  config.py      settings from .env
  schemas.py     Pydantic models
  chunker.py     markdown -> chunks (pure)
  db.py          Weaviate schema + loading
  retrieval.py   version detection + Weaviate queries
  abstention.py  "I don't know" templates + conflict candidates
  prompts.py     system prompt + numbered sources
  citations.py   parse and validate the LLM's citations
  llm.py         one-method LLM interface + Gemini
  pipeline.py    the /ask flow, gate by gate
  main.py        FastAPI app and error handlers
scripts/         ingest.py, run_evals.py
data/            docs/ and eval/
tests/
```

The full design, alternatives considered and limitations are in [ARCHITECTURE.md](ARCHITECTURE.md).
