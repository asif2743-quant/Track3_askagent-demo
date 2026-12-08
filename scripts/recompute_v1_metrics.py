"""
Recompute V1 naive metrics from the checkpoint — no LLM calls.

Fixes cases where V1's refusal detector used strict is_refusal(), which only
matched the exact phrase 'I don't know based on the provided documents.' The
naive model typically apologises with curly apostrophes instead, which broke
substring matching. Since all answers are already in the checkpoint, we just
re-derive is_refusal and refusal_ok for V1 — nothing is re-run.

Usage:
    python scripts/recompute_v1_metrics.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage8_evaluate import (
    CHECKPOINT_PATH, RESULTS_PATH, SYSTEMS, _is_naive_refusal,
)
from src.metrics import (
    aggregate, exact_match_tool, recall_at_k, refusal_correct,
)


def recompute_record(r: dict) -> dict:
    """Recompute deterministic metrics for one record without touching the LLM."""
    qtype = r.get("type")

    # Refusal detection — only re-derive for V1; V2/V3 used strict is_refusal
    if r.get("system") == "v1_naive":
        is_ref = _is_naive_refusal(r.get("answer", ""))
    else:
        is_ref = r.get("is_refusal", False)
    r["is_refusal"] = is_ref

    if qtype == "unanswerable":
        r["refusal_ok"] = refusal_correct(is_ref)
    else:
        r["refusal_ok"] = None

    if qtype == "tool":
        r["tool_exact_match"] = exact_match_tool(
            r.get("answer", ""),
            r.get("expected_value"),
            r.get("expected_keywords"),
        )
    else:
        r["tool_exact_match"] = None
    return r


def main() -> None:
    print("=" * 70)
    print("Recompute V1 metrics from checkpoint (no LLM calls)")
    print("=" * 70)

    if not CHECKPOINT_PATH.exists():
        print(f"No checkpoint at {CHECKPOINT_PATH}")
        sys.exit(1)

    ckpt = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    print(f"Loaded checkpoint: { {s: len(ckpt.get(s, [])) for s in SYSTEMS} }")

    # Print V1 unanswerable diagnostics
    print("\nV1 unanswerable — per-question refusal detection:")
    for r in ckpt.get("v1_naive", []):
        if r.get("type") == "unanswerable":
            before = r.get("refusal_ok")
            new = recompute_record(r)
            print(f"  {r['qid']}  is_refusal={new['is_refusal']}  "
                  f"refusal_ok {before} -> {new['refusal_ok']}  | "
                  f"{r['answer'][:60]}")

    # Recompute all records (updates refusal_ok for V1 unanswerable,
    # tool_exact_match for V1 tool questions, leaves everything else alone)
    for system_name in SYSTEMS:
        ckpt[system_name] = [recompute_record(r) for r in ckpt.get(system_name, [])]

    # Save back to checkpoint
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, indent=2), encoding="utf-8")
    print(f"\nUpdated checkpoint: {CHECKPOINT_PATH}")

    # Rebuild summary and stage8_evaluation.json
    summary = {}
    for s in SYSTEMS:
        rows = ckpt.get(s, [])
        if rows:
            summary[s] = aggregate(rows)

    payload = {
        "stage": 8,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": {"systems": SYSTEMS, "recomputed": True},
        "summary": summary,
        "results": {s: ckpt.get(s, []) for s in SYSTEMS},
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Updated evaluation: {RESULTS_PATH}")

    # Print updated summary
    print("\n" + "=" * 70)
    print("Updated summary")
    print("=" * 70)
    for s in SYSTEMS:
        m = summary.get(s, {})
        if not m:
            continue
        print(f"\n{s}:")
        print(f"  n                = {m.get('n')}")
        print(f"  recall@k         = {m.get('recall_at_k')}")
        print(f"  correctness_avg  = {m.get('correctness_avg')}")
        print(f"  faithfulness_avg = {m.get('faithfulness_avg')}")
        print(f"  tool_em_rate     = {m.get('tool_em_rate')}")
        print(f"  refusal_acc      = {m.get('refusal_acc')}")
    print("\nNo LLM calls were made.")


if __name__ == "__main__":
    main()