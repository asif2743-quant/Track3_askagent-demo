"""
Stage 4 — Baseline RAG pipeline driver.

Runs 10 test cases against src.rag_pipeline.rag_answer():
  7 answerable (each expects one specific doc and one keyword)
  3 unanswerable (each expects an explicit refusal)

Saves results to outputs/results/stage4_baseline.json and writes
notebooks/Stage4_RAG_Pipeline.ipynb.

Run from project root:
  python scripts/stage4_rag_baseline.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import LLM_MODEL, TOP_K
from src.rag_pipeline import rag_answer, is_refusal

RESULTS_PATH = ROOT / "outputs" / "results" / "stage4_baseline.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage4_RAG_Pipeline.ipynb"


# ===========================================================================
#  Test cases
# ===========================================================================
TEST_CASES: list[dict] = [
    {
        "query": "What is the fee for a 36-page, 5-year e-passport on normal service?",
        "expected_doc_ids": ["PASS-001"],
        "expected_refusal": False,
        "expected_keywords": ["9000"],
    },
    {
        "query": "How do I track my passport application status?",
        "expected_doc_ids": ["PASS-005"],
        "expected_refusal": False,
        "expected_keywords": ["9988"],
    },
    {
        "query": "What is the deadline for filing the income tax return for Tax Year 2026?",
        "expected_doc_ids": ["TAX-001"],
        "expected_refusal": False,
        "expected_keywords": ["31 october", "october 31", "31-10-2026"],
    },
    {
        "query": "What documents do I need for a Punjab learner permit?",
        "expected_doc_ids": ["DL-002"],
        "expected_refusal": False,
        "expected_keywords": ["medical certificate"],
    },
    {
        "query": "What are the NICOP fees for Zone A applicants?",
        "expected_doc_ids": ["CNIC-007"],
        "expected_refusal": False,
        "expected_keywords": ["usd 39", "39 usd", "$39", "39"],
    },
    {
        "query": "Can I renew my passport online?",
        "expected_doc_ids": ["PASS-007"],
        "expected_refusal": False,
        "expected_keywords": ["12 month"],
    },
    {
        "query": "How much does a Smart NIC urgent processing cost?",
        "expected_doc_ids": ["CNIC-001"],
        "expected_refusal": False,
        "expected_keywords": ["1500"],
    },
    {
        "query": "What is the weather in Lahore today?",
        "expected_doc_ids": [],
        "expected_refusal": True,
        "expected_keywords": [],
    },
    {
        "query": "Who is the Prime Minister of Pakistan?",
        "expected_doc_ids": [],
        "expected_refusal": True,
        "expected_keywords": [],
    },
    {
        "query": "How do I apply for a Sindh driving licence?",
        "expected_doc_ids": ["DL-006"],
        "expected_refusal": False,
        "expected_keywords": ["dls", "sindh"],
    },
]


# ===========================================================================
#  Matching helpers
# ===========================================================================
def _normalize(text: str) -> str:
    """Lowercase, remove commas entirely so '9,000' matches '9000',
    then collapse whitespace."""
    text = (text or "").lower().replace(",", "")
    return re.sub(r"\s+", " ", text).strip()


def keyword_hit(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return True
    a = _normalize(answer)
    return any(_normalize(kw) in a for kw in keywords)


def doc_hit(expected_ids: list[str], observed_ids: list[str]) -> bool:
    if not expected_ids:
        return True
    return any(d in observed_ids for d in expected_ids)


# ===========================================================================
#  One test case
# ===========================================================================
def run_case(case: dict, index: int, total: int) -> dict:
    print(f"\n[{index}/{total}] {case['query']}")
    result = rag_answer(case["query"], k=TOP_K)

    retrieved_ids = [s["doc_id"] for s in result["sources"]]
    cited_ids = [s["doc_id"] for s in result["cited_sources"]]

    retrieval_hit = doc_hit(case["expected_doc_ids"], retrieved_ids[:5])
    citation_hit = doc_hit(case["expected_doc_ids"], cited_ids)
    kw_hit = keyword_hit(result["answer"], case["expected_keywords"])

    if case["expected_refusal"]:
        passed = result["is_refusal"]
    else:
        passed = (not result["is_refusal"]) and retrieval_hit and kw_hit

    print(f"  ok={result['ok']}  refusal={result['is_refusal']}  "
          f"duration={result['duration_s']}s  chunks={result['num_chunks']}")
    if result["error"]:
        print(f"  ERROR: {result['error']}")
    print(f"  retrieved: {retrieved_ids}")
    print(f"  cited    : {cited_ids}")
    print(f"  answer   : {result['answer'][:200]}{'...' if len(result['answer']) > 200 else ''}")
    print(f"  expected={case['expected_doc_ids']}  "
          f"retrieval_hit={retrieval_hit} citation_hit={citation_hit} "
          f"keyword_hit={kw_hit} → {'[PASS]' if passed else '[FAIL]'}")

    return {
        "index": index,
        "query": case["query"],
        "ok": result["ok"],
        "error": result["error"],
        "answer": result["answer"],
        "is_refusal": result["is_refusal"],
        "expected_refusal": case["expected_refusal"],
        "num_chunks": result["num_chunks"],
        "retrieved_doc_ids": retrieved_ids,
        "cited_doc_ids": cited_ids,
        "expected_doc_ids": case["expected_doc_ids"],
        "expected_keywords": case["expected_keywords"],
        "retrieval_hit": retrieval_hit,
        "citation_hit": citation_hit,
        "keyword_hit": kw_hit,
        "passed": passed,
        "duration_s": result["duration_s"],
    }


# ===========================================================================
#  Orchestrator
# ===========================================================================
def run_all_tests() -> dict:
    print("=" * 70)
    print("Stage 4 — Baseline RAG pipeline")
    print("=" * 70)
    print(f"model: {LLM_MODEL}  |  k = {TOP_K}  |  cases = {len(TEST_CASES)}")

    started = time.time()
    rows: list[dict] = []
    for i, case in enumerate(TEST_CASES, start=1):
        rows.append(run_case(case, i, len(TEST_CASES)))

    elapsed = round(time.time() - started, 1)
    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    failed = total - passed

    answerable = [r for r in rows if not r["expected_refusal"]]
    unanswerable = [r for r in rows if r["expected_refusal"]]
    retrieval_hits = sum(1 for r in answerable if r["retrieval_hit"])
    citation_hits = sum(1 for r in answerable if r["citation_hit"])
    kw_hits = sum(1 for r in answerable if r["keyword_hit"])
    refusals_ok = sum(1 for r in unanswerable if r["is_refusal"])
    no_citation = sum(1 for r in answerable if not r["cited_doc_ids"])

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total cases            : {total}")
    print(f"Passed                 : {passed}")
    print(f"Failed                 : {failed}")
    print(f"Answerable cases       : {len(answerable)}")
    print(f"  retrieval@k hits     : {retrieval_hits}/{len(answerable)}")
    print(f"  citation hits        : {citation_hits}/{len(answerable)}")
    print(f"  keyword hits         : {kw_hits}/{len(answerable)}")
    print(f"  answers without cite : {no_citation}/{len(answerable)}")
    print(f"Unanswerable cases     : {len(unanswerable)}")
    print(f"  correct refusals     : {refusals_ok}/{len(unanswerable)}")
    print(f"Total wall time        : {elapsed}s")
    print("=" * 70)

    summary = {
        "stage": 4,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": LLM_MODEL,
        "k": TOP_K,
        "total": total,
        "passed": passed,
        "failed": failed,
        "answerable": len(answerable),
        "retrieval_hits": retrieval_hits,
        "citation_hits": citation_hits,
        "keyword_hits": kw_hits,
        "no_citation": no_citation,
        "unanswerable": len(unanswerable),
        "correct_refusals": refusals_ok,
        "wall_time_s": elapsed,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Results saved to {RESULTS_PATH}")

    return {"summary": summary, "results": rows}


# ===========================================================================
#  Notebook generator
# ===========================================================================
def _md(cell_id: str, text: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {},
            "source": text.splitlines(keepends=True)}


def _code(cell_id: str, text: str) -> dict:
    return {"cell_type": "code", "id": cell_id, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def write_notebook() -> Path:
    intro_md = """\
# Stage 4 — Baseline RAG Pipeline

`retrieve()` from Stage 2 → numbered context `[1] [2] [3] …` → Groq
`openai/gpt-oss-120b` with `ANSWER_PROMPT` → answer with citations.

Two hard requirements from the brief:

1. **Every factual sentence cites its sources** as `[1]`, `[2]`, …
2. **If the context does not contain the answer**, the system must say
   exactly: *"I don't know based on the provided documents."*

This stage becomes the RAG-only core of **V2** in the Stage 8 comparison
(Stage 5 wraps it inside LangGraph agents; Stage 6 adds the CRAG paper
extension as V3).
"""

    root_cell = """\
from pathlib import Path
import os, sys, json

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    example_md = """\
## 1. Single query — full walkthrough

Runs one factual query end-to-end and prints: retrieved chunks, numbered
context the LLM saw, the answer, which sources were cited, and whether the
answer is a refusal.
"""

    example_code = """\
from src.rag_pipeline import rag_answer, build_context

query = 'What is the fee for a 36-page, 5-year e-passport on normal service?'
result = rag_answer(query, k=5)

print('QUERY:', result['query'])
print('chunks retrieved:', result['num_chunks'], '| refusal:', result['is_refusal'])
print()
print('RETRIEVED CHUNKS (top-5):')
for s in result['sources']:
    print(f"  [{s['rank']}] {s['doc_id']} (score={s['score']:.3f}) — {s['title']}")

print()
print('CONTEXT (first 500 chars of what the LLM saw):')
context, _ = build_context([{**s, 'text': ''} for s in []]) if False else ('', None)
# Rebuild context the same way rag_answer did, using the real chunks:
from src.retrieval import retrieve
chunks = retrieve(query, k=5)
context, _ = build_context(chunks)
print(context[:500] + '...')

print()
print('ANSWER:')
print(result['answer'])

print()
print('CITED SOURCES:')
for s in result['cited_sources']:
    print(f"  [{s['rank']}] {s['doc_id']} — {s['title']}")
print()
print('Ranks cited:', result['cited_ranks'])
print('Duration:', result['duration_s'], 's')
"""

    refusal_md = """\
## 2. Unanswerable query — must refuse

The corpus is about Pakistani citizen services. This query is out of scope.
The pipeline should retrieve the least-irrelevant chunks and then refuse,
saying exactly: *"I don't know based on the provided documents."*
"""

    refusal_code = """\
for q in [
    'What is the weather in Lahore today?',
    'Who is the Prime Minister of Pakistan?',
    'What is the average rainfall in Karachi in July?',
]:
    r = rag_answer(q, k=5)
    tag = '[REFUSED]' if r['is_refusal'] else '[ANSWERED]'
    print(f'{tag} {q}')
    print(f'   answer: {r["answer"][:160]}')
    print(f'   chunks: {r["num_chunks"]}  cited: {r["cited_ranks"]}')
    print()
"""

    batch_md = """\
## 3. Batch test — 10 cases (7 answerable, 3 unanswerable)

For each answerable case we record:

- `retrieval_hit` — is any expected document in the top-5 retrieved chunks?
- `citation_hit` — did the LLM actually cite one of those documents?
- `keyword_hit` — does the answer contain the expected fact(s)?

For each unanswerable case we record whether the answer is a refusal.
"""

    batch_code = """\
from scripts.stage4_rag_baseline import run_all_tests

summary = run_all_tests()
"""

    table_md = """\
## 4. Results table
"""

    table_code = """\
import json
from pathlib import Path

payload = json.loads(Path('outputs/results/stage4_baseline.json').read_text())
rows = payload['results']

print(f"{'#':<2} {'PASS':<5} {'retr':<5} {'cite':<5} {'kw':<5} {'refuse':<6} {'query':<55}")
print('-' * 95)
for r in rows:
    print(f"{r['index']:<2} "
          f"{'Y' if r['passed'] else 'N':<5} "
          f"{'Y' if r['retrieval_hit'] else '-':<5} "
          f"{'Y' if r['citation_hit'] else '-':<5} "
          f"{'Y' if r['keyword_hit'] else '-':<5} "
          f"{'Y' if r['is_refusal'] else '-':<6} "
          f"{r['query'][:55]}")
print()
print('Summary:', json.dumps(payload['summary'], indent=2))
"""

    checklist_md = """\
## Stage 4 checklist

- [ ] All 10 cases pass (7 answerable + 3 unanswerable)
- [ ] Every answerable answer contains at least one `[N]` citation
- [ ] Every unanswerable query returns
      *"I don't know based on the provided documents."*
- [ ] `outputs/results/stage4_baseline.json` saved (used by Stage 8)

## Handoff to Stage 5 — LangGraph agents

`src.rag_pipeline` is the reusable core. Stage 5 wraps it inside a
`StateGraph` with five nodes:

- `router` — decides retrieval / tool / both / out_of_scope
- `retrieval` — optionally rewrites the query and retrieves chunks
- `tool` — calls `fee_calculator` or `processing_date_calculator`
- `answer` — writes the cited answer (calls `ANSWER_PROMPT`)
- `verifier` — checks the answer against sources; on failure, retries up
  to `MAX_RETRIES = 2`

`rewrite_query()` and `is_refusal()` (already in `src/rag_pipeline`) are
imported by the graph nodes.
"""

    cells = [
        _md("s4-intro", intro_md),
        _code("s4-root", root_cell),
        _md("s4-example-md", example_md),
        _code("s4-example", example_code),
        _md("s4-refusal-md", refusal_md),
        _code("s4-refusal", refusal_code),
        _md("s4-batch-md", batch_md),
        _code("s4-batch", batch_code),
        _md("s4-table-md", table_md),
        _code("s4-table", table_code),
        _md("s4-checklist", checklist_md),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return NOTEBOOK_PATH


# ===========================================================================
#  Entry point
# ===========================================================================
if __name__ == "__main__":
    summary = run_all_tests()
    nb = write_notebook()
    print(f"Notebook written: {nb}")
    print("Stage 4 complete. Open notebooks/Stage4_RAG_Pipeline.ipynb")
    if summary["summary"]["failed"] > 0:
        raise SystemExit(1)