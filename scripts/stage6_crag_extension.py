"""
Stage 6 — Corrective RAG (CRAG) extension driver.

Compares V2 (Stage 5 baseline) vs V3 (Stage 6 CRAG) on 9 test cases.
Writes:
  outputs/results/stage6_crag.json
  outputs/graphs/langgraph_crag.mmd + .png
  notebooks/Stage6_CRAG_Extension.ipynb

Run from project root:
  python scripts/stage6_crag_extension.py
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

from config.settings import (
    CRAG_MAX_CORRECTIONS,
    CRAG_THRESHOLD,
    CRAG_TOP_K,
    LLM_MODEL,
    MAX_RETRIES,
)
from src.agents.graph import run_agent as run_v2
from src.agents.graph_crag import build_crag_graph, run_crag_agent as run_v3

RESULTS_PATH = ROOT / "outputs" / "results" / "stage6_crag.json"
GRAPHS_DIR = ROOT / "outputs" / "graphs"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage6_CRAG_Extension.ipynb"


# ===========================================================================
#  Test cases (same 6 from Stage 5 + 3 fresh ones for CRAG coverage)
# ===========================================================================
TEST_CASES: list[dict] = [
    {
        "query": "What is the fee for a 36-page, 5-year e-passport on normal service?",
        "expected_routes": {"tool", "retrieval", "both"},
        "expected_keyword": "9000",
    },
    {
        "query": "How much is the fee for a 72-page, 10-year e-passport with urgent processing?",
        "expected_routes": {"tool", "retrieval", "both"},
        "expected_keyword": "40500",
    },
    {
        "query": (
            "If I apply for an e-passport on 2026-11-16 with normal processing, "
            "when will it be ready?"
        ),
        "expected_routes": {"tool"},
        "expected_keyword": ["2026-12", "december 2026", "dec 2026"],
    },
    {
        "query": (
            "What documents do I need for a Punjab learner permit, "
            "and what is the total fee for a 1-year car licence?"
        ),
        "expected_routes": {"both"},
        # Tuple = AND: "medical" (docs) plus one fee value (fee).
        "expected_keyword": ("medical", ["1980", "1830", "1350"]),
    },
    {
        "query": "What is the weather in Lahore today?",
        "expected_routes": {"out_of_scope"},
        "expected_keyword": None,
    },
    {
        "query": "What is the deadline for filing income tax return for Tax Year 2026?",
        "expected_routes": {"retrieval", "both"},
        "expected_keyword": "31 october",
    },
    # --- Stage 6 coverage additions ---
    {
        "query": "What is the fee for a first standard CNIC in Pakistan?",
        "expected_routes": {"retrieval", "both", "tool"},
        "expected_keyword": ["free of charge", "no charge", "zero fee", "free"],
    },
    {
        "query": "Can I renew an expired passport online, and what is the 12-month rule?",
        "expected_routes": {"retrieval", "both"},
        "expected_keyword": "12 month",
    },
    {
        "query": "Can I use my Pakistani driving licence to drive in Europe?",
        "expected_routes": {"retrieval", "both"},
        "expected_keyword": ["international driving permit", "idp", "1949"],
    },
]


# ===========================================================================
#  Matching helpers (Unicode-folded, supports str/list/tuple)
# ===========================================================================
_UNICODE_FOLD = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",
})


def _normalize(text: str) -> str:
    text = (text or "").translate(_UNICODE_FOLD).lower().replace(",", "")
    return re.sub(r"\s+", " ", text).strip()


def keyword_hit(answer: str, keyword) -> bool:
    """Return True if keyword (str / list / tuple) matches the answer.

    - str   → must contain that string
    - list  → must contain at least one of the alternatives (OR)
    - tuple → must contain all of the alternatives (AND)
    """
    if keyword is None:
        return True
    if isinstance(keyword, tuple):
        return all(keyword_hit(answer, kw) for kw in keyword)
    if isinstance(keyword, list):
        return any(keyword_hit(answer, kw) for kw in keyword)
    return _normalize(keyword) in _normalize(answer)


def scope_refusal(answer: str) -> bool:
    a = _normalize(answer)
    return any(k in a for k in ("outside my scope", "can help with", "citizen services"))


def _evaluate(state: dict, case: dict) -> dict:
    answer = state.get("answer", "")
    route = state.get("route", "?")
    expected_routes = set(case["expected_routes"])
    route_ok = route in expected_routes
    kw_ok = scope_refusal(answer) if expected_routes == {"out_of_scope"} \
        else keyword_hit(answer, case.get("expected_keyword"))
    return {
        "route": route,
        "route_ok": route_ok,
        "answer": answer,
        "keyword_hit": kw_ok,
        "passed": kw_ok and route_ok,
        "is_refusal": state.get("is_refusal", False),
        "cited_ranks": state.get("cited_ranks", []),
        "verification": state.get("verification", {}),
        "retries": state.get("retries", 0),
        "tool_result_ok": (state.get("tool_result") or {}).get("ok"),
    }


# ===========================================================================
#  One V2 vs V3 comparison
# ===========================================================================
def run_case_both(case: dict, i: int, n: int) -> dict:
    print(f"\n[{i}/{n}] {case['query']}")

    # Give the rate-limit window room to breathe between cases
    if i > 1:
        time.sleep(2.0)

    # --- V2 (Stage 5 baseline) ---
    t0 = time.time()
    v2_state = run_v2(case["query"], max_retries=MAX_RETRIES)
    v2_dur = round(time.time() - t0, 2)
    v2 = _evaluate(v2_state, case)
    print(f"  V2 route={v2['route']:<13} pass={v2['passed']} "
          f"cited={v2['cited_ranks']} dur={v2_dur}s")

    # Breathe between V2 and V3
    time.sleep(1.5)

    # --- V3 (Stage 6 CRAG) ---
    t0 = time.time()
    v3_state = run_v3(case["query"], max_retries=MAX_RETRIES)
    v3_dur = round(time.time() - t0, 2)
    v3 = _evaluate(v3_state, case)
    corrections = v3_state.get("crag_corrections", 0)
    best = v3_state.get("crag_best_score", 0.0)
    action = v3_state.get("crag_action", "accept")
    print(f"  V3 route={v3['route']:<13} pass={v3['passed']} "
          f"cited={v3['cited_ranks']} dur={v3_dur}s "
          f"best={best:.3f} action={action} corrections={corrections}")

    for step in v3_state.get("trace", []):
        if step.get("node") in ("crag_grader", "crag_corrective"):
            extras = {k: v for k, v in step.items()
                      if k not in ("node", "duration_s")}
            print(f"    · {step['node']:<15} {extras}")

    print(f"  → V2 {'[PASS]' if v2['passed'] else '[FAIL]'}  "
          f"V3 {'[PASS]' if v3['passed'] else '[FAIL]'}")

    return {
        "index": i,
        "query": case["query"],
        "expected_routes": sorted(case["expected_routes"]),
        "expected_keyword": str(case.get("expected_keyword")),
        "v2_route": v2["route"], "v2_passed": v2["passed"],
        "v2_answer": v2["answer"], "v2_cited_ranks": v2["cited_ranks"],
        "v2_duration_s": v2_dur, "v2_is_refusal": v2["is_refusal"],
        "v3_route": v3["route"], "v3_passed": v3["passed"],
        "v3_answer": v3["answer"], "v3_cited_ranks": v3["cited_ranks"],
        "v3_duration_s": v3_dur, "v3_is_refusal": v3["is_refusal"],
        "v3_crag_best_score": best,
        "v3_crag_action": action,
        "v3_crag_corrections": corrections,
        "v3_retries": v3["retries"],
        "v3_verifier_supported": v3["verification"].get("supported"),
    }


# ===========================================================================
#  Save the CRAG graph picture
# ===========================================================================
def save_crag_graph() -> dict:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_crag_graph()
    vis = graph.get_graph()
    mmd_path = GRAPHS_DIR / "langgraph_crag.mmd"
    png_path = GRAPHS_DIR / "langgraph_crag.png"
    png_ok = False
    try:
        mmd_path.write_text(vis.draw_mermaid(), encoding="utf-8")
        print(f"Mermaid graph saved: {mmd_path}")
    except Exception as exc:
        print(f"Mermaid save failed: {exc}")
    try:
        png_path.write_bytes(vis.draw_mermaid_png())
        png_ok = True
        print(f"PNG graph saved: {png_path}")
    except Exception as exc:
        print(f"PNG save skipped (network required): {exc}")
    return {"mmd": str(mmd_path),
            "png": str(png_path) if png_ok else None,
            "png_ok": png_ok}


# ===========================================================================
#  Notebook generator
# ===========================================================================
def _md(cid: str, text: str) -> dict:
    return {"cell_type": "markdown", "id": cid, "metadata": {},
            "source": text.splitlines(keepends=True)}


def _code(cid: str, text: str) -> dict:
    return {"cell_type": "code", "id": cid, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def write_notebook() -> Path:
    intro = """\
# Stage 6 — Corrective RAG (CRAG) Extension

**Paper extension** on top of Stage 5. Adds a **chunk grader** between
retrieval and answer:

retrieval → crag_grader ─┬─→ answer → verifier → (retry | end)
└─→ crag_corrective → crag_grader (once)

Each retrieved chunk is scored 0–1 via `CRAG_GRADER_PROMPT`. When the best
score falls below `CRAG_THRESHOLD`, the pipeline issues a corrective re-query
with `CRAG_TOP_K` chunks, then grades again (hard-capped at
`CRAG_MAX_CORRECTIONS = 1`). Tool path, out-of-scope path, and verifier
retry path are untouched, so Stage 8 gets a clean **V2 vs V3** ablation.
"""

    root = """\
from pathlib import Path
import os, sys, json

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    build_md = "## 1. Build V2 (Stage 5) and V3 (Stage 6) graphs, save CRAG picture"
    build = """\
from src.agents.graph import build_graph
from src.agents.graph_crag import build_crag_graph
from scripts.stage6_crag_extension import save_crag_graph

v2 = build_graph()
v3 = build_crag_graph()
print('V2 nodes:', sorted(v2.get_graph().nodes.keys()))
print('V3 nodes:', sorted(v3.get_graph().nodes.keys()))
graph_info = save_crag_graph()
graph_info
"""

    single_md = "## 2. Single case through V3 — full CRAG trace"
    single = """\
from src.agents.graph_crag import run_crag_agent

state = run_crag_agent('Can I use my Pakistani driving licence to drive in Europe?')
print('route:', state.get('route', '?'))
print('answer:', state.get('answer', '')[:300])
print('crag_best_score:', round(state.get('crag_best_score', 0.0), 3))
print('crag_action:', state.get('crag_action'))
print('crag_corrections:', state.get('crag_corrections', 0))
print()
print('TRACE:')
for step in state.get('trace', []):
    print(' ', step)
"""

    batch_md = "## 3. Batch — V2 vs V3 on 9 cases"
    batch = """\
from scripts.stage6_crag_extension import TEST_CASES, run_case_both

rows = []
for i, case in enumerate(TEST_CASES, start=1):
    rows.append(run_case_both(case, i, len(TEST_CASES)))

v2_pass = sum(1 for r in rows if r['v2_passed'])
v3_pass = sum(1 for r in rows if r['v3_passed'])
corrections = sum(r['v3_crag_corrections'] for r in rows)
print()
print(f'V2 passed: {v2_pass}/{len(rows)}')
print(f'V3 passed: {v3_pass}/{len(rows)}')
print(f'Corrections fired (V3 total): {corrections}')
"""

    summary_md = "## 4. Comparison table"
    summary = """\
import pandas as pd

df = pd.DataFrame([{
    'query': r['query'][:50],
    'V2 route': r['v2_route'],
    'V3 route': r['v3_route'],
    'V3 best': round(r['v3_crag_best_score'], 2),
    'V3 action': r['v3_crag_action'],
    'V3 corr': r['v3_crag_corrections'],
    'V2 pass': r['v2_passed'],
    'V3 pass': r['v3_passed'],
} for r in rows])
print(df.to_string(index=False))
"""

    checklist_md = """\
## Stage 6 checklist

- [ ] V2 (Stage 5 baseline) still passes all cases — **no regression**
- [ ] V3 (CRAG) passes at least as many cases as V2
- [ ] `crag_grader` fires on every retrieval-based case and records `best_score`
- [ ] When `best_score < CRAG_THRESHOLD`, `crag_corrective` fires (bounded by `CRAG_MAX_CORRECTIONS`)
- [ ] Tool path, out-of-scope path, and retry path unchanged from Stage 5
- [ ] CRAG graph saved to `outputs/graphs/langgraph_crag.mmd` and `.png`

## Handoff to Stage 7

Stage 7 builds the 30-question test set (`data/processed/test_set.jsonl`)
with 18 answerable + 8 tool + 4 unanswerable questions. Stage 8 will then run
**V2 (Stage 5)**, **V3 (Stage 6 CRAG)**, and a **V1 (naive no-retrieval baseline)**
side-by-side and compute recall@k, correctness, faithfulness, and
refusal accuracy.
"""

    cells = [
        _md("s6-intro", intro),
        _code("s6-root", root),
        _md("s6-build-md", build_md),
        _code("s6-build", build),
        _md("s6-single-md", single_md),
        _code("s6-single", single),
        _md("s6-batch-md", batch_md),
        _code("s6-batch", batch),
        _md("s6-summary-md", summary_md),
        _code("s6-summary", summary),
        _md("s6-checklist", checklist_md),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return NOTEBOOK_PATH


# ===========================================================================
#  Orchestrator
# ===========================================================================
def run_all() -> dict:
    print("=" * 70)
    print("Stage 6 — Corrective RAG (CRAG)")
    print("=" * 70)
    print(f"model: {LLM_MODEL}  |  threshold: {CRAG_THRESHOLD}  "
          f"|  max_corrections: {CRAG_MAX_CORRECTIONS}  |  crag_k: {CRAG_TOP_K}")

    print("\nCRAG graph visualisation:")
    graph_info = save_crag_graph()
    # Grace period so a just-finished Stage 5 does not consume the rate window
    print("\nWaiting 30s for rate-limit window to reset before case 1...")
    time.sleep(30.0)

    rows: list[dict] = []
    t0 = time.time()
    for i, case in enumerate(TEST_CASES, start=1):
        rows.append(run_case_both(case, i, len(TEST_CASES)))
    elapsed = round(time.time() - t0, 1)

    total = len(rows)
    v2_pass = sum(1 for r in rows if r["v2_passed"])
    v3_pass = sum(1 for r in rows if r["v3_passed"])
    corrections = sum(r["v3_crag_corrections"] for r in rows)
    corrected_cases = [r["index"] for r in rows if r["v3_crag_corrections"] > 0]
    avg_best = round(sum(r["v3_crag_best_score"] for r in rows) / total, 3)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total cases             : {total}")
    print(f"V2 passed               : {v2_pass}/{total}")
    print(f"V3 passed               : {v3_pass}/{total}")
    print(f"V3 corrections fired    : {corrections}  (cases: {corrected_cases or 'none'})")
    print(f"V3 avg best_score       : {avg_best}")
    print(f"Regression from V2→V3   : {'NO' if v3_pass >= v2_pass else 'YES'}")
    print(f"Total wall time         : {elapsed}s")
    print("=" * 70)

    summary = {
        "stage": 6,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": LLM_MODEL,
        "crag_threshold": CRAG_THRESHOLD,
        "crag_max_corrections": CRAG_MAX_CORRECTIONS,
        "crag_top_k": CRAG_TOP_K,
        "total": total,
        "v2_passed": v2_pass,
        "v3_passed": v3_pass,
        "corrections_fired": corrections,
        "corrected_cases": corrected_cases,
        "avg_best_score": avg_best,
        "regression": v3_pass < v2_pass,
        "wall_time_s": elapsed,
        "graph": graph_info,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"Results saved: {RESULTS_PATH}")
    return {"summary": summary, "results": rows}


if __name__ == "__main__":
    out = run_all()
    nb = write_notebook()
    print(f"Notebook written: {nb}")
    print("Stage 6 complete. Open notebooks/Stage6_CRAG_Extension.ipynb")
    if out["summary"]["regression"]:
        raise SystemExit(1)