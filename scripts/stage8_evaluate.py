"""
Stage 8 — Evaluate V1 (naive), V2 (Stage 5), V3 (Stage 6 CRAG).

Runs 30 questions x 3 systems, computes:
  - recall@k        (answerable)
  - correctness     (answerable + tool)   LLM judge 1-5
  - faithfulness    (answerable + tool)   LLM judge 1-5
  - tool exact-match (tool)
  - refusal accuracy (unanswerable)

CHECKPOINTING: results are saved after each question to
outputs/results/stage8_checkpoint.json. Re-running resumes from the last
completed question — safe to Ctrl+C and resume after a rate-limit pause.

CLI:
  python scripts/stage8_evaluate.py              # all three systems
  python scripts/stage8_evaluate.py --system v1_naive    # only V1
  python scripts/stage8_evaluate.py --system v2_stage5   # only V2
  python scripts/stage8_evaluate.py --system v3_crag     # only V3

Run from project root.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import JUDGE_MODEL, LLM_MODEL, PROCESSED_DIR

from src.agents.graph import run_agent as run_v2
from src.agents.graph_crag import run_crag_agent as run_v3
from src.judge import judge_correctness, judge_faithfulness
from src.llm import get_llm
try:
    from src.llm import key_count
except ImportError:
    def key_count():
        return 1
from src.metrics import (
    aggregate,
    exact_match_tool,
    recall_at_k,
    refusal_correct,
)
from src.rag_pipeline import _clean_content, is_refusal

TEST_SET_PATH = PROCESSED_DIR / "test_set.jsonl"
CHECKPOINT_PATH = ROOT / "outputs" / "results" / "stage8_checkpoint.json"
RESULTS_PATH = ROOT / "outputs" / "results" / "stage8_evaluation.json"
CSV_PATH = ROOT / "outputs" / "results" / "stage8_evaluation.csv"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage8_Evaluation.ipynb"

SYSTEMS = ["v1_naive", "v2_stage5", "v3_crag"]


# ===========================================================================
#  V1 naive baseline
# ===========================================================================
_APOSTROPHE_FOLD = str.maketrans({
    "\u2018": "'",   # left single quote
    "\u2019": "'",   # right single quote (curly apostrophe)
    "\u201a": "'",   # single low quote
    "\u201b": "'",   # single high-reversed quote
    "\u2032": "'",   # prime
    "\u00b4": "'",   # acute accent
})


def _is_naive_refusal(answer: str) -> bool:
    """Permissive refusal detector for V1 naive baseline.

    V2/V3 use strict is_refusal() (exact sentence 'I don't know based on the
    provided documents.'). The naive model has no such instruction, so it
    apologises in natural language with CURLY apostrophes ('), which breaks
    substring matching unless normalized. This function:
      - folds curly/typographic apostrophes to straight '
      - matches common refusal phrasings on SHORT answers only (<=250 chars)
      - so a hedged but real answer ('I'm not sure if this applies, but...')
        is not falsely marked as a refusal
    """
    if not answer:
        return False
    a = answer.translate(_APOSTROPHE_FOLD).lower().strip()
    # V2/V3-style structured refusal, just in case
    if "i don't know based on the provided documents" in a:
        return True
    # Only treat short answers as refusals
    if len(answer) > 250:
        return False
    refusal_patterns = (
        "i don't have",       "i do not have",
        "i don't know",       "i do not know",
        "i cannot",           "i can't",
        "i'm unable",         "i am unable",
        "i'm not able",       "i am not able",
        "unable to provide",  "unable to answer",
        "cannot provide",     "cannot answer",
        "no information available",
        "not available",
    )
    return any(p in a for p in refusal_patterns)



NAIVE_PROMPT = """You are a helpful Pakistani citizen-services assistant.
Answer the question accurately from your knowledge of Pakistani passports,
CNIC/NADRA, driving licences, and FBR income tax. Be concise.
Do not cite sources.
If you do not know, say so briefly.

Question: {question}
Answer:"""


def run_naive(question: str, max_attempts: int = 3) -> dict:
    for attempt in range(max_attempts):
        try:
            llm = get_llm(max_tokens=400)
            resp = llm.invoke(NAIVE_PROMPT.format(question=question))
            answer = _clean_content(resp.content)
            if answer:
                return {
                    "question": question,
                    "answer": answer,
                    "route": "naive",
                    "is_refusal": _is_naive_refusal(answer),
                    "sources": [],
                    "retrieved_chunks": [],
                    "cited_ranks": [],
                    "tool_result": None,
                }
        except Exception:
            pass
        if attempt < max_attempts - 1:
            time.sleep(20 * (attempt + 1))
    return {
        "question": question, "answer": "", "route": "naive",
        "is_refusal": False, "sources": [], "retrieved_chunks": [],
        "cited_ranks": [], "tool_result": None,
    }


# ===========================================================================
#  Checkpointing
# ===========================================================================
def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {s: [] for s in SYSTEMS}


def save_checkpoint(data: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ===========================================================================
#  Test set
# ===========================================================================
def load_test_set() -> list[dict]:
    if not TEST_SET_PATH.exists():
        raise FileNotFoundError(
            f"Missing {TEST_SET_PATH}. Run Stage 7 first."
        )
    return [
        json.loads(line)
        for line in TEST_SET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ===========================================================================
#  Per-question evaluation
# ===========================================================================
def evaluate_one(question_rec: dict, system_name: str, state: dict) -> dict:
    qtype = question_rec["type"]
    answer = state.get("answer", "")
    sources = state.get("sources", [])
    retrieved = state.get("retrieved_chunks", [])
    retrieved_ids = [c.get("doc_id") for c in retrieved if c.get("doc_id")]
    is_ref = state.get("is_refusal", False)

    recall = None
    if qtype == "answerable":
        recall = recall_at_k(retrieved_ids, question_rec.get("expected_doc_ids", []))

    correctness = None
    if qtype in ("answerable", "tool"):
        correctness = judge_correctness(
            question_rec["question"], question_rec["reference_answer"], answer
        )

    faithfulness = None
    if qtype in ("answerable", "tool") and sources:
        faithfulness = judge_faithfulness(
            question_rec["question"], sources, answer
        )

    tool_em = None
    if qtype == "tool":
        tool_em = exact_match_tool(
            answer,
            question_rec.get("expected_value"),
            question_rec.get("expected_keywords"),
        )

    refusal_ok = None
    if qtype == "unanswerable":
        refusal_ok = refusal_correct(is_ref)

    return {
        "system": system_name,
        "qid": question_rec["qid"],
        "type": qtype,
        "category": question_rec["category"],
        "question": question_rec["question"],
        "answer": answer,
        "is_refusal": is_ref,
        "route": state.get("route", "naive" if system_name == "v1_naive" else "?"),
        "cited_ranks": state.get("cited_ranks", []),
        "num_sources": len(sources),
        "recall_at_k": recall,
        "correctness_score": (correctness or {}).get("score"),
        "correctness_reason": (correctness or {}).get("reason"),
        "faithfulness_score": (faithfulness or {}).get("score"),
        "faithfulness_reason": (faithfulness or {}).get("reason"),
        "tool_exact_match": tool_em,
        "refusal_ok": refusal_ok,
    }


# ===========================================================================
#  Run one system
# ===========================================================================
def run_system(system_name: str, test_set: list[dict], checkpoint: dict) -> list[dict]:
    """Run all questions for `system_name`, skipping any qid already present
    in the checkpoint. This lets us re-run a targeted subset (e.g. after
    fixing a bug) by removing those qids from the checkpoint — the rest are
    left untouched and NOT re-evaluated (saving API calls).
    """
    results = list(checkpoint.get(system_name, []))
    done_qids = {r["qid"] for r in results}
    total = len(test_set)
    already = len(done_qids)
    if already:
        print(f"  Resuming {system_name}: {already}/{total} already done, "
              f"running {total - already}")

    for i, q in enumerate(test_set):
        if q["qid"] in done_qids:
            continue
        print(f"\n[{system_name}] [{i+1}/{total}] {q['qid']} — {q['question'][:70]}")
        t0 = time.time()

        try:
            if system_name == "v1_naive":
                state = run_naive(q["question"])
            elif system_name == "v2_stage5":
                state = run_v2(q["question"])
            elif system_name == "v3_crag":
                state = run_v3(q["question"])
            else:
                raise ValueError(f"Unknown system {system_name}")
        except Exception as exc:
            print(f"  !! system error: {exc}")
            state = {"answer": "", "sources": [], "retrieved_chunks": [],
                     "is_refusal": False, "route": "error", "cited_ranks": []}

        result = evaluate_one(q, system_name, state)
        result["duration_s"] = round(time.time() - t0, 2)
        results.append(result)
        results.sort(key=lambda r: r["qid"])   # keep Q001..Q030 ordering
        checkpoint[system_name] = results
        save_checkpoint(checkpoint)

        print(f"  recall={result['recall_at_k']}  corr={result['correctness_score']}  "
              f"faith={result['faithfulness_score']}  tool_em={result['tool_exact_match']}  "
              f"refusal_ok={result['refusal_ok']}  dur={result['duration_s']}s")
        print(f"  ans: {result['answer'][:100]}")

        time.sleep(5.0)   # increased from 2.5s → 5s to reduce throttling

    return results


# ===========================================================================
#  CSV export
# ===========================================================================
def write_csv(all_results: dict) -> None:
    import csv

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "system", "qid", "type", "category", "question", "answer",
        "route", "cited_ranks", "num_sources", "duration_s",
        "recall_at_k", "correctness_score", "faithfulness_score",
        "tool_exact_match", "refusal_ok",
    ]
    with CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for system_name in SYSTEMS:
            for r in all_results.get(system_name, []):
                row = {k: r.get(k) for k in fields}
                if isinstance(row.get("cited_ranks"), list):
                    row["cited_ranks"] = "|".join(str(x) for x in row["cited_ranks"])
                # Strip newlines from freeform text for CSV sanity
                for k in ("question", "answer"):
                    if isinstance(row.get(k), str):
                        row[k] = row[k].replace("\n", " ")
                w.writerow(row)
    print(f"CSV written: {CSV_PATH}")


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
# Stage 8 — Evaluation (V1 vs V2 vs V3)

Compares three systems on the 30-question test set:

- **V1 naive** — direct LLM, no retrieval/tools
- **V2 Stage 5** — full LangGraph agent
- **V3 CRAG** — Stage 6 corrective variant

Metrics: recall@k (answerable), correctness (LLM judge 1–5), faithfulness
(LLM judge 1–5), exact-match (tool questions), refusal accuracy
(unanswerable).
"""

    setup = """\
from pathlib import Path
import os, sys, json
import pandas as pd

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

RESULTS_PATH = Path('outputs/results/stage8_evaluation.json')
data = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
summary = data['summary']
results = data['results']
print('Loaded evaluation from', RESULTS_PATH)
"""

    summary_cell = """\
import pandas as pd

df_summary = pd.DataFrame([
    {'system': k, **v} for k, v in summary.items()
])
print(df_summary.to_string(index=False))
"""

    per_q_cell = """\
df_all = pd.concat([pd.DataFrame(results[s]) for s in ('v1_naive', 'v2_stage5', 'v3_crag')],
                    ignore_index=True)
cols = ['system', 'qid', 'type', 'route', 'recall_at_k', 'correctness_score',
        'faithfulness_score', 'tool_exact_match', 'refusal_ok']
print(df_all[cols].to_string(index=False))
"""

    failures_cell = """\
# Show every question where correctness_score <= 3 for any system
fails = df_all[(df_all['correctness_score'].notna()) & (df_all['correctness_score'] <= 3)]
if len(fails) == 0:
    print('No low-correctness answers (score <= 3).')
else:
    print(f'{len(fails)} low-correctness rows:')
    for _, r in fails.iterrows():
        print(f"  {r['system']:<12} {r['qid']}  corr={r['correctness_score']}  "
              f"{r['question'][:60]}")
"""

    tool_cell = """\
# Tool questions: exact-match and correctness per system
tool_df = df_all[df_all['type'] == 'tool'][
    ['system', 'qid', 'correctness_score', 'tool_exact_match']
]
print(tool_df.to_string(index=False))
"""

    unans_cell = """\
# Unanswerable: refusal accuracy per system
unans = df_all[df_all['type'] == 'unanswerable'][['system', 'qid', 'refusal_ok']]
print(unans.to_string(index=False))
"""

    checklist = """\
## Stage 8 checklist

- [ ] All three systems have 30 results
- [ ] V1 naive has lower recall than V2/V3 (proves retrieval matters)
- [ ] V2 vs V3 faithfulness shows CRAG's effect
- [ ] Tool exact-match rate is high (tools are deterministic)
- [ ] Refusal accuracy is high (unanswerable questions rejected)

## Handoff to Stage 9

Stage 9 reads `outputs/results/stage8_evaluation.json` and produces the
bar charts for the report: recall, correctness, faithfulness, tool-EM,
refusal-accuracy by system.
"""

    cells = [
        _md("s8-intro", intro),
        _code("s8-setup", setup),
        _md("s8-summary-md", "## 1. Aggregate metrics per system"),
        _code("s8-summary", summary_cell),
        _md("s8-perq-md", "## 2. Per-question results"),
        _code("s8-perq", per_q_cell),
        _md("s8-fails-md", "## 3. Low-correctness answers (score <= 3)"),
        _code("s8-fails", failures_cell),
        _md("s8-tool-md", "## 4. Tool questions"),
        _code("s8-tool", tool_cell),
        _md("s8-unans-md", "## 5. Unanswerable — refusal accuracy"),
        _code("s8-unans", unans_cell),
        _md("s8-checklist", checklist),
    ]
    nb = {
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
        json.dumps(nb, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return NOTEBOOK_PATH


# ===========================================================================
#  Orchestrator
# ===========================================================================
def run_all(system_filter: str = "all") -> dict:
    print("=" * 70)
    print("Stage 8 — Evaluation (V1 vs V2 vs V3)")
    print("=" * 70)
    print(f"model: {LLM_MODEL}  |  judge: {JUDGE_MODEL}  |  keys: {key_count()}")

    test_set = load_test_set()
    print(f"Loaded test set: {len(test_set)} questions")

    checkpoint = load_checkpoint()
    for s in SYSTEMS:
        done = len(checkpoint.get(s, []))
        print(f"  {s}: {done}/{len(test_set)} already done")

    to_run = SYSTEMS if system_filter == "all" else [system_filter]
    t0 = time.time()

    for s in to_run:
        print(f"\n{'-' * 70}\nRunning {s}\n{'-' * 70}")
        run_system(s, test_set, checkpoint)

    elapsed = round(time.time() - t0, 1)
    checkpoint = load_checkpoint()

    summary = {}
    for s in SYSTEMS:
        rows = checkpoint.get(s, [])
        if rows:
            summary[s] = aggregate(rows)

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for s in SYSTEMS:
        m = summary.get(s, {})
        print(f"\n{s}:")
        print(f"  n                = {m.get('n')}")
        print(f"  recall@k         = {m.get('recall_at_k')}")
        print(f"  correctness_avg  = {m.get('correctness_avg')}")
        print(f"  faithfulness_avg = {m.get('faithfulness_avg')}")
        print(f"  tool_em_rate     = {m.get('tool_em_rate')}")
        print(f"  refusal_acc      = {m.get('refusal_acc')}")
    print(f"\nWall time for this run: {elapsed}s")
    print("=" * 70)

    payload = {
        "stage": 8,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {
            "llm_model": LLM_MODEL,
            "judge_model": JUDGE_MODEL,
            "systems": SYSTEMS,
            "test_set_size": len(test_set),
        },
        "summary": summary,
        "results": {s: checkpoint.get(s, []) for s in SYSTEMS},
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results saved: {RESULTS_PATH}")

    write_csv(payload["results"])
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--system",
        choices=["v1_naive", "v2_stage5", "v3_crag", "all"],
        default="all",
        help="Which system to evaluate (default: all). Resumable.",
    )
    parser.add_argument(
        "--qids",
        default=None,
        help="Comma-separated qids to run (e.g. Q001,Q002). Default: all.",
    )
    args = parser.parse_args()

    # Optional qid filter — used to split a big run into halves
    qid_filter = None
    if args.qids:
        qid_filter = {q.strip().upper() for q in args.qids.split(",") if q.strip()}
        print(f"[filter] running only: {sorted(qid_filter)}")

    # Patch test_set load if filter is set
    import scripts.stage8_evaluate as _s8
    _orig_load = _s8.load_test_set
    def _filtered_load():
        return [r for r in _orig_load() if r["qid"] in qid_filter]
    if qid_filter:
        _s8.load_test_set = _filtered_load

    out = run_all(system_filter=args.system)
    nb = write_notebook()
    print(f"Notebook written: {nb}")
    print("Stage 8 complete. Open notebooks/Stage8_Evaluation.ipynb")