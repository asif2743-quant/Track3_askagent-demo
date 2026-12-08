"""
Stage 5 — LangGraph agents driver.

Runs 6 test cases covering every route (retrieval, tool x 2, both,
out_of_scope, retrieval for tax). Saves results and the graph picture.
Writes notebooks/Stage5_LangGraph_Agents.ipynb.

Run from project root:
  python scripts/stage5_langgraph_agents.py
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

from config.settings import LLM_MODEL, MAX_RETRIES
from src.agents.graph import build_graph, run_agent

RESULTS_PATH = ROOT / "outputs" / "results" / "stage5_agents.json"
GRAPHS_DIR = ROOT / "outputs" / "graphs"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage5_LangGraph_Agents.ipynb"


# ===========================================================================
#  Test cases — one per route, with acceptable-route sets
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
        # Tuple = AND. Require docs keyword "medical" AND at least one real
        # fee value. Acceptable values cover learner (500), permanent with
        # test fee (1980), without test fee (1830), and licence only (1350).
        "expected_keyword": ("medical", ["1980", "1830", "1350"]),
        # NEW flag: reject answers that only refuse the fee half.
        "require_not_refusal": True,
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
]


# ===========================================================================
#  Matching helpers
# ===========================================================================
# Unicode characters that LLMs commonly emit but that break plain substring
# matching. Each is mapped to its ASCII equivalent so "2026‑12‑15" (U+2011
# hyphens) and "2026-12-15" (ASCII hyphens) compare equal.
_UNICODE_FOLD = str.maketrans({
    "\u2010": "-",   # hyphen
    "\u2011": "-",   # non-breaking hyphen
    "\u2012": "-",   # figure dash
    "\u2013": "-",   # en dash
    "\u2014": "-",   # em dash
    "\u2015": "-",   # horizontal bar
    "\u2212": "-",   # minus sign
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote
    "\u201a": "'",   # single low quote
    "\u201b": "'",   # single high-reversed quote
    "\u201c": '"',   # left double quote
    "\u201d": '"',   # right double quote
    "\u201e": '"',   # double low quote
    "\u00a0": " ",   # non-breaking space
    "\u2009": " ",   # thin space
    "\u202f": " ",   # narrow no-break space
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


# ===========================================================================
#  One case
# ===========================================================================
def run_case(case: dict, i: int, n: int) -> dict:
    print(f"\n[{i}/{n}] {case['query']}")
    t0 = time.time()
    state = run_agent(case["query"], max_retries=MAX_RETRIES)
    duration = round(time.time() - t0, 2)

    route = state.get("route", "?")
    answer = state.get("answer", "")
    cited = state.get("cited_ranks", [])
    verif = state.get("verification", {})
    retries = state.get("retries", 0)
    trace = state.get("trace", [])
    trace_nodes = [s.get("node") for s in trace]

    expected_routes = set(case["expected_routes"])
    route_ok = route in expected_routes

    if expected_routes == {"out_of_scope"}:
        kw_ok = scope_refusal(answer)
    else:
        kw_ok = keyword_hit(answer, case.get("expected_keyword"))

    # Reject hollow passes: if the case demands a real (non-refusal) answer
    # and the model refused, force FAIL regardless of keyword match.
    if case.get("require_not_refusal") and state.get("is_refusal", False):
        kw_ok = False

    # Accept a clean tool→retrieval fallback as a pass (robustness, not failure).
    tool_failed = (state.get("tool_result") or {}).get("ok") is False
    fallback_ok = (
        not route_ok
        and kw_ok
        and tool_failed
        and "tool" in trace_nodes
        and "retrieval" in trace_nodes
        and trace_nodes.index("tool") < trace_nodes.index("retrieval")
    )
    passed = kw_ok and (route_ok or fallback_ok)

    print(
        f"  route={route} (expected one of {sorted(expected_routes)})  "
        f"retries={retries}  supported={verif.get('supported')}  "
        f"duration={duration}s"
    )
    print(f"  cited_ranks={cited}")
    print(f"  answer: {answer[:220]}{'...' if len(answer) > 220 else ''}")
    print(f"  → {'[PASS]' if passed else '[FAIL]'}")

    # print trace compactly
    for step in trace:
        node = step.get("node")
        extras = {k: v for k, v in step.items() if k not in ("node", "duration_s")}
        print(f"    · {node:<14} {extras}")

    return {
        "index": i,
        "query": case["query"],
        "expected_routes": sorted(expected_routes),
        "route": route,
        "route_reason": state.get("route_reason", ""),
        "tool_name": state.get("tool_name"),
        "tool_args": state.get("tool_args", {}),
        "tool_result_ok": (state.get("tool_result") or {}).get("ok"),
        "answer": answer,
        "is_refusal": state.get("is_refusal", False),
        "cited_ranks": cited,
        "num_sources": len(state.get("sources", [])),
        "verification": verif,
        "retries": retries,
        "expected_keyword": case.get("expected_keyword"),
        "keyword_hit": kw_ok,
        "route_ok": route_ok,
        "fallback_ok": fallback_ok,
        "passed": passed,
        "duration_s": duration,
    }


# ===========================================================================
#  Graph picture
# ===========================================================================
def save_graph_pictures() -> dict:
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_graph()
    vis = graph.get_graph()

    mmd_path = GRAPHS_DIR / "langgraph.mmd"
    png_path = GRAPHS_DIR / "langgraph.png"
    png_ok = False
    try:
        mmd_path.write_text(vis.draw_mermaid(), encoding="utf-8")
        print(f"Mermaid graph saved: {mmd_path}")
    except Exception as exc:
        print(f"Mermaid save failed: {exc}")

    try:
        png_bytes = vis.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        png_ok = True
        print(f"PNG graph saved: {png_path}")
    except Exception as exc:
        print(f"PNG save skipped (network required): {exc}")

    return {
        "mmd": str(mmd_path),
        "png_ok": png_ok,
        "png": str(png_path) if png_ok else None,
    }


# ===========================================================================
#  Notebook generator
# ===========================================================================
def _md(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code(cell_id: str, text: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def write_notebook() -> Path:
    intro_md = """\
# Stage 5 — LangGraph Agents

The full agentic system: **router → (retrieval | tool | both | out_of_scope)
→ answer → verifier → (retry | end)**.

- **Router** — decides `retrieval`, `tool`, `both`, or `out_of_scope`
- **Retrieval** — rewrites the question and retrieves chunks (also runs on retry, and as a fallback when a tool fails)
- **Tool** — extracts arguments and calls `fee_calculator` or `processing_date_calculator`
- **Answer** — builds numbered context (documents + tool result) and generates a cited answer
- **Verifier** — checks the answer is supported; sends the question back up to `MAX_RETRIES = 2` times if not

The compiled graph's Mermaid text and PNG are saved to `outputs/graphs/` for the report.
"""

    root_cell = """\
from pathlib import Path
import os, sys, json

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    builder_md = "## 1. Build the graph and save its picture"
    builder = """\
from src.agents.graph import build_graph
from scripts.stage5_langgraph_agents import save_graph_pictures

graph = build_graph()
info = save_graph_pictures()
info
"""

    retrieval_md = "## 2. Retrieval route — full state trace"
    retrieval = """\
from src.agents.graph import run_agent

state = run_agent('What is the fee for a 36-page, 5-year e-passport on normal service?')
print('route:', state.get('route', '?'))
print('answer:', state.get('answer', 'No answer')[:300])
print()
print('TRACE:')
for step in state.get('trace', []):
    print(' ', step)    
"""

    tool_md = "## 3. Tool route — fee calculation"
    tool = """\
state = run_agent(
    'How much is the fee for a 72-page, 10-year e-passport with urgent processing?'
)
# The router may choose "retrieval" or "tool" for fee questions.
# .get() keeps this cell runnable on either route.
print('route:', state.get('route', '?'))
print('tool_name:', state.get('tool_name'))
print('tool_args:', state.get('tool_args', '— not used (router chose retrieval) —'))
print('tool_result:', state.get('tool_result', '— not used (router chose retrieval) —'))
print('answer:', state.get('answer', 'No answer')[:300])
print('cited_ranks:', state.get('cited_ranks', []))
print()
print('TRACE:')
for step in state.get('trace', []):
    print(' ', step)
"""

    date_md = "## 4. Tool route — processing-date calculation"
    date = """\
state = run_agent(
    'If I apply for an e-passport on 2026-11-16 with normal processing, when will it be ready?'
)
print('route:', state.get('route', '?'))
print('tool_name:', state.get('tool_name'))
print('tool_args:', state.get('tool_args', '— not available —'))
print('tool_result:', state.get('tool_result', '— not available —'))
print('answer:', state.get('answer', 'No answer')[:300])
print('cited_ranks:', state.get('cited_ranks', []))
"""

    both_md = "## 5. Both route — documents + tool combined"
    both = """\
state = run_agent(
    'What documents do I need for a Punjab learner permit, and what is the total fee for a 1-year car licence?'
)
print('route:', state.get('route', '?'))
print('tool_result:', state.get('tool_result', '— not available —'))
print('sources:', [(s['rank'], s['doc_id']) for s in state.get('sources', [])])
print('answer:', state.get('answer', 'No answer')[:400])
print('cited_ranks:', state.get('cited_ranks', []))
"""

    scope_md = "## 6. Out-of-scope route — polite refusal"
    scope = """\
state = run_agent('What is the weather in Lahore today?')
print('route:', state.get('route', '?'))
print('answer:', state.get('answer', 'No answer'))
print('is_refusal:', state.get('is_refusal', False))
"""

    batch_md = "## 7. Batch — 6 test cases (all routes)"
    batch = """\
from scripts.stage5_langgraph_agents import TEST_CASES, run_case

rows = []
for i, case in enumerate(TEST_CASES, start=1):
    rows.append(run_case(case, i, len(TEST_CASES)))

passed = sum(1 for r in rows if r['passed'])
print()
print(f'PASSED: {passed}/{len(rows)}')
"""

    summary_md = "## 8. Compact results table"
    summary = """\
import pandas as pd

df = pd.DataFrame([{
    'query': r['query'][:55],
    'route': r['route'],
    'retries': r['retries'],
    'tool_ok': r['tool_result_ok'],
    'cited': r['cited_ranks'],
    'supported': r['verification'].get('supported'),
    'pass': r['passed'],
} for r in rows])
print(df.to_string(index=False))
"""

    checklist_md = """\
## Stage 5 checklist

- [ ] All 6 test cases pass (each route represented)
- [ ] Router correctly classifies `retrieval` / `tool` / `both` / `out_of_scope`
- [ ] Tool route returns the exact fee / date from Stage 3
- [ ] Both route produces citations that include both documents and the tool result
- [ ] Out-of-scope query returns a polite scope refusal
- [ ] Verifier runs and reports `supported=True` on every passing case
- [ ] Graph Mermaid text saved to `outputs/graphs/langgraph.mmd`
- [ ] Graph PNG saved to `outputs/graphs/langgraph.png` (if network available)

## Handoff to Stage 6 — CRAG extension

Stage 6 adds **Corrective RAG** on top of this graph: each retrieved chunk is
graded 0–1 for relevance (`CRAG_GRADER_PROMPT`); if the best score is below a
threshold the retrieval node issues a corrective re-query before continuing.
The rest of the graph (router, tool, answer, verifier) is untouched, so the
comparison in Stage 8 is a clean `V2` (Stage 5) vs `V3` (Stage 6) ablation.
"""

    cells = [
        _md("s5-intro", intro_md),
        _code("s5-root", root_cell),
        _md("s5-builder-md", builder_md),
        _code("s5-builder", builder),
        _md("s5-retr-md", retrieval_md),
        _code("s5-retr", retrieval),
        _md("s5-tool-md", tool_md),
        _code("s5-tool", tool),
        _md("s5-date-md", date_md),
        _code("s5-date", date),
        _md("s5-both-md", both_md),
        _code("s5-both", both),
        _md("s5-scope-md", scope_md),
        _code("s5-scope", scope),
        _md("s5-batch-md", batch_md),
        _code("s5-batch", batch),
        _md("s5-summary-md", summary_md),
        _code("s5-summary", summary),
        _md("s5-checklist", checklist_md),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return NOTEBOOK_PATH


# ===========================================================================
#  Orchestrator
# ===========================================================================
def run_all() -> dict:
    print("=" * 70)
    print("Stage 5 — LangGraph agents")
    print("=" * 70)
    print(f"model: {LLM_MODEL}  |  max_retries: {MAX_RETRIES}")

    print("\nGraph visualisation:")
    graph_info = save_graph_pictures()

    rows: list[dict] = []
    t0 = time.time()
    for i, case in enumerate(TEST_CASES, start=1):
        rows.append(run_case(case, i, len(TEST_CASES)))
    elapsed = round(time.time() - t0, 1)

    total = len(rows)
    passed = sum(1 for r in rows if r["passed"])
    routes = {r["route"] for r in rows}
    retries_total = sum(r["retries"] for r in rows)
    supported = sum(1 for r in rows if r["verification"].get("supported"))

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total cases            : {total}")
    print(f"Passed                 : {passed}")
    print(f"Failed                 : {total - passed}")
    print(f"Routes exercised       : {sorted(routes)}")
    print(f"Retries across cases   : {retries_total}")
    print(f"Verifier supported     : {supported}/{total}")
    print(f"Total wall time        : {elapsed}s")
    print("=" * 70)

    summary = {
        "stage": 5,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": LLM_MODEL,
        "max_retries": MAX_RETRIES,
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "routes_exercised": sorted(routes),
        "retries_total": retries_total,
        "verifier_supported": supported,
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
    print("Stage 5 complete. Open notebooks/Stage5_LangGraph_Agents.ipynb")
    if out["summary"]["failed"] > 0:
        raise SystemExit(1)