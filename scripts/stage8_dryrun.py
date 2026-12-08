"""
Stage 8 DRY RUN — validate the evaluation pipeline with zero LLM API calls.

Checks:
  1. All imports resolve (config, judge, metrics, graphs, tools)
  2. test_set.jsonl has 30 records with required fields per type
  3. V2 and V3 graphs compile
  4. Tools return expected values (pure Python)
  5. Metric functions compute correctly on mock inputs
  6. Judge JSON parser handles fenced JSON
  7. evaluate_one() produces correct dict shape for all 3 question types
     (judges are mocked — no API calls)
  8. aggregate() computes correct means on mock rows
  9. Checkpoint save/load round-trips
 10. CSV writer produces a valid file

Usage:
  python scripts/stage8_dryrun.py

Exit code 0 = safe to run Stage 8 for real.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


passed = 0
failed = 0
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global passed, failed
    if condition:
        passed += 1
        print(f"  [OK]   {name}")
    else:
        failed += 1
        failures.append(name)
        print(f"  [FAIL] {name}  {detail}")


print("=" * 70)
print("Stage 8 — DRY RUN (no LLM calls)")
print("=" * 70)


# ---------------------------------------------------------------------------
# 1. Imports
# ---------------------------------------------------------------------------
print("\n[1] Imports")
try:
    from config.settings import JUDGE_MODEL, LLM_MODEL, PROCESSED_DIR
    check("config.settings", True)
except Exception as e:
    check("config.settings", False, str(e))
    sys.exit(1)

try:
    from src.judge import judge_correctness, judge_faithfulness, _extract_json
    check("src.judge", True)
except Exception as e:
    check("src.judge", False, str(e))
    sys.exit(1)

try:
    from src.metrics import (
        aggregate, exact_match_tool, recall_at_k, refusal_correct, normalize,
    )
    check("src.metrics", True)
except Exception as e:
    check("src.metrics", False, str(e))
    sys.exit(1)

try:
    from src.agents.graph import build_graph
    check("src.agents.graph", True)
except Exception as e:
    check("src.agents.graph", False, str(e))
    sys.exit(1)

try:
    from src.agents.graph_crag import build_crag_graph
    check("src.agents.graph_crag", True)
except Exception as e:
    check("src.agents.graph_crag", False, str(e))
    sys.exit(1)

try:
    from src.llm import get_llm, key_count
    check(f"src.llm.get_llm + key_count ({key_count()} key(s))", True)
except ImportError as e:
    check("src.llm.get_llm + key_count", False, str(e))
    sys.exit(1)

try:
    from src.tools import fee_calculator, processing_date_calculator
    check("src.tools", True)
except Exception as e:
    check("src.tools", False, str(e))
    sys.exit(1)

try:
    from src.rag_pipeline import _clean_content, is_refusal
    check("src.rag_pipeline", True)
except Exception as e:
    check("src.rag_pipeline", False, str(e))
    sys.exit(1)

try:
    from scripts.stage8_evaluate import (
        evaluate_one, load_checkpoint, save_checkpoint, write_csv,
    )
    check("scripts.stage8_evaluate", True)
except Exception as e:
    check("scripts.stage8_evaluate", False, str(e))
    sys.exit(1)


# ---------------------------------------------------------------------------
# 2. Test set integrity
# ---------------------------------------------------------------------------
print("\n[2] Test set (data/processed/test_set.jsonl)")
TEST_SET_PATH = PROCESSED_DIR / "test_set.jsonl"

if not TEST_SET_PATH.exists():
    check("test_set.jsonl exists", False, str(TEST_SET_PATH))
    sys.exit(1)

test_set = [
    json.loads(line)
    for line in TEST_SET_PATH.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
check("test_set.jsonl exists", True)
check("30 records", len(test_set) == 30, f"(got {len(test_set)})")

type_counts: dict[str, int] = {}
for r in test_set:
    type_counts[r["type"]] = type_counts.get(r["type"], 0) + 1
check("18 answerable", type_counts.get("answerable") == 18,
      f"(got {type_counts.get('answerable')})")
check("8 tool", type_counts.get("tool") == 8, f"(got {type_counts.get('tool')})")
check("4 unanswerable", type_counts.get("unanswerable") == 4,
      f"(got {type_counts.get('unanswerable')})")

missing: list[str] = []
for r in test_set:
    qid = r.get("qid", "?")
    for f in ("qid", "type", "category", "question", "reference_answer"):
        if f not in r:
            missing.append(f"{qid}.{f}")
    if r["type"] == "answerable":
        for f in ("expected_doc_ids", "expected_keywords"):
            if f not in r:
                missing.append(f"{qid}.{f}")
    if r["type"] == "tool":
        for f in ("tool_name", "tool_args", "expected_value", "expected_keywords"):
            if f not in r:
                missing.append(f"{qid}.{f}")
    if r["type"] == "unanswerable":
        if "reason" not in r:
            missing.append(f"{qid}.reason")
check("all required fields present", len(missing) == 0,
      f"missing={missing[:5]}")


# ---------------------------------------------------------------------------
# 3. Graph compilation (no invoke)
# ---------------------------------------------------------------------------
print("\n[3] Graph compilation (no LLM calls)")
try:
    v2 = build_graph()
    check("V2 graph compiles", v2 is not None)
    check("V2 has answer node", "answer" in v2.get_graph().nodes)
except Exception as e:
    check("V2 graph compiles", False, str(e))

try:
    v3 = build_crag_graph()
    check("V3 graph compiles", v3 is not None)
    check("V3 has crag_grader node", "crag_grader" in v3.get_graph().nodes)
except Exception as e:
    check("V3 graph compiles", False, str(e))


# ---------------------------------------------------------------------------
# 4. Tools (pure Python)
# ---------------------------------------------------------------------------
print("\n[4] Tools (pure Python)")
try:
    fee = fee_calculator(service="passport", pages=72,
                         validity_years=10, processing="urgent")
    check("fee_calculator 72p/10y/urgent = 40500",
          fee.get("total") == 40500, f"got {fee.get('total')}")
except Exception as e:
    check("fee_calculator works", False, str(e))

try:
    dt = processing_date_calculator(start_date="2026-11-16",
                                    service="passport", processing_mode="normal")
    check("processing_date 2026-11-16 + 21 wd = 2026-12-15",
          dt.get("completion_date") == "2026-12-15",
          f"got {dt.get('completion_date')}")
except Exception as e:
    check("processing_date_calculator works", False, str(e))


# ---------------------------------------------------------------------------
# 5. Metrics
# ---------------------------------------------------------------------------
print("\n[5] Metric functions")
check("recall_at_k hit", recall_at_k(["PASS-001", "PASS-002"], ["PASS-001"]) == 1)
check("recall_at_k miss", recall_at_k(["PASS-002"], ["PASS-001"]) == 0)
check("recall_at_k empty retrieved", recall_at_k([], ["PASS-001"]) == 0)
check("recall_at_k N/A", recall_at_k(["PASS-001"], []) is None)
check("exact_match_tool value hit",
      exact_match_tool("The fee is 9,000 PKR", 9000, ["9000"]) is True)
check("exact_match_tool keyword hit",
      exact_match_tool("Total Rs 9000", 9000, ["9000"]) is True)
check("exact_match_tool miss",
      exact_match_tool("unknown", 9000, ["9000"]) is False)
check("refusal_correct True", refusal_correct(True) is True)
check("refusal_correct False", refusal_correct(False) is False)
check("normalize unicode hyphen",
      normalize("2026\u201112\u201115") == "2026-12-15")


# ---------------------------------------------------------------------------
# 6. Judge JSON parser (no LLM)
# ---------------------------------------------------------------------------
print("\n[6] Judge parser")
check("_extract_json fenced",
      _extract_json('```json\n{"score": 4, "reason": "good"}\n```') ==
      {"score": 4, "reason": "good"})
check("_extract_json bare",
      _extract_json('{"score": 3}') == {"score": 3})
check("_extract_json invalid",
      _extract_json("not json") is None)


# ---------------------------------------------------------------------------
# 7. evaluate_one with mocked judges
# ---------------------------------------------------------------------------
print("\n[7] evaluate_one (judges mocked — no LLM)")

def _fake_corr(*a, **k):
    return {"score": 4, "reason": "mocked"}

def _fake_faith(*a, **k):
    return {"score": 5, "reason": "mocked", "unsupported_claims": []}

mock_state = {
    "answer": "The fee is Rs 40,500 [1].",
    "sources": [{"rank": 1, "title": "PASS-001",
                 "text": "72-page, 10-year urgent: Rs 40,500"}],
    "retrieved_chunks": [{"doc_id": "PASS-001", "chunk_id": "PASS-001_c0"}],
    "is_refusal": False,
    "route": "retrieval",
    "cited_ranks": [1],
}

with patch("scripts.stage8_evaluate.judge_correctness", _fake_corr), \
     patch("scripts.stage8_evaluate.judge_faithfulness", _fake_faith):

    # answerable
    q_a = next(r for r in test_set if r["type"] == "answerable")
    row_a = evaluate_one(q_a, "v2_stage5", mock_state)
    check("answerable: recall populated", row_a["recall_at_k"] in (0, 1))
    check("answerable: correctness=4", row_a["correctness_score"] == 4)
    check("answerable: faithfulness=5", row_a["faithfulness_score"] == 5)
    check("answerable: tool_em None", row_a["tool_exact_match"] is None)
    check("answerable: refusal_ok None", row_a["refusal_ok"] is None)

    # tool
    q_t = next(r for r in test_set if r["type"] == "tool")
    row_t = evaluate_one(q_t, "v2_stage5", mock_state)
    check("tool: recall None", row_t["recall_at_k"] is None)
    check("tool: correctness=4", row_t["correctness_score"] == 4)
    check("tool: tool_em in (T/F)", row_t["tool_exact_match"] in (True, False))
    check("tool: refusal_ok None", row_t["refusal_ok"] is None)

    # unanswerable
    q_u = next(r for r in test_set if r["type"] == "unanswerable")
    refusal_state = dict(mock_state, answer="I don't know.", is_refusal=True)
    row_u = evaluate_one(q_u, "v2_stage5", refusal_state)
    check("unanswerable: recall None", row_u["recall_at_k"] is None)
    check("unanswerable: correctness None", row_u["correctness_score"] is None)
    check("unanswerable: refusal_ok True", row_u["refusal_ok"] is True)


# ---------------------------------------------------------------------------
# 8. aggregate
# ---------------------------------------------------------------------------
print("\n[8] aggregate()")
mock_rows = [
    {"recall_at_k": 1, "correctness_score": 4, "faithfulness_score": 4,
     "tool_exact_match": None, "refusal_ok": None},
    {"recall_at_k": 0, "correctness_score": 2, "faithfulness_score": 3,
     "tool_exact_match": None, "refusal_ok": None},
    {"recall_at_k": None, "correctness_score": 5, "faithfulness_score": 5,
     "tool_exact_match": True, "refusal_ok": None},
    {"recall_at_k": None, "correctness_score": None, "faithfulness_score": None,
     "tool_exact_match": None, "refusal_ok": True},
]
agg = aggregate(mock_rows)
check("aggregate n=4", agg["n"] == 4)
check("aggregate recall=0.5", agg["recall_at_k"] == 0.5)
check("aggregate corr=3.667", agg["correctness_avg"] == 3.667)
check("aggregate faith=4.0", agg["faithfulness_avg"] == 4.0)
check("aggregate tool_em=1.0", agg["tool_em_rate"] == 1.0)
check("aggregate refusal=1.0", agg["refusal_acc"] == 1.0)


# ---------------------------------------------------------------------------
# 9. Checkpoint roundtrip
# ---------------------------------------------------------------------------
print("\n[9] Checkpoint roundtrip")
import scripts.stage8_evaluate as s8

with tempfile.TemporaryDirectory() as tmpdir:
    tmp_ckpt = Path(tmpdir) / "checkpoint.json"
    orig_ckpt = s8.CHECKPOINT_PATH
    s8.CHECKPOINT_PATH = tmp_ckpt
    try:
        data = {"v1_naive": [{"qid": "Q001"}], "v2_stage5": [], "v3_crag": []}
        save_checkpoint(data)
        loaded = load_checkpoint()
        check("save/load roundtrip", loaded == data)
        check("has v1_naive", "v1_naive" in loaded)
        check("has v2_stage5", "v2_stage5" in loaded)
        check("has v3_crag", "v3_crag" in loaded)
    finally:
        s8.CHECKPOINT_PATH = orig_ckpt


# ---------------------------------------------------------------------------
# 10. CSV writer
# ---------------------------------------------------------------------------
print("\n[10] CSV writer")
with tempfile.TemporaryDirectory() as tmpdir:
    tmp_csv = Path(tmpdir) / "eval.csv"
    orig_csv = s8.CSV_PATH
    s8.CSV_PATH = tmp_csv
    try:
        write_csv({
            "v1_naive": [{
                "system": "v1_naive", "qid": "Q001", "type": "answerable",
                "category": "passport", "question": "test",
                "answer": "test answer", "route": "naive",
                "cited_ranks": [], "num_sources": 0, "duration_s": 1.0,
                "recall_at_k": None, "correctness_score": 4,
                "faithfulness_score": None,
                "tool_exact_match": None, "refusal_ok": None,
            }],
            "v2_stage5": [],
            "v3_crag": [],
        })
        check("CSV file written", tmp_csv.exists())
        if tmp_csv.exists():
            with tmp_csv.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            check("CSV has 1 data row", len(rows) == 1)
            check("CSV has system column",
                  rows[0].get("system") == "v1_naive")
    finally:
        s8.CSV_PATH = orig_csv


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"Dry run result: {passed} passed, {failed} failed")
print("=" * 70)

if failed > 0:
    print("\nFailures:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)

print("\nALL CHECKS PASSED — safe to run Stage 8 for real.")
print("Recommended (split to respect rate limits):")
print("  python scripts/stage8_evaluate.py --system v1_naive")
print("  (wait 60s) python scripts/stage8_evaluate.py --system v2_stage5")
print("  (wait 60s) python scripts/stage8_evaluate.py --system v3_crag")