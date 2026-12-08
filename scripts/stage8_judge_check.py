"""
Manual judge verification for Part D requirement:
'check the judge yourself on 10 questions.'

Two phases:
  PHASE 1 — extract 10 questions with reference, model answer, and judge score
             into a readable file you can print/read.
  PHASE 2 — prompt you for your own 1-5 score for each; save and report
             agreement (exact match + within-1-tolerance) with the judge.

The 10 questions are selected deterministically to cover:
  - 3 systems (V1, V2, V3)
  - answerable + tool types
  - high AND low judge scores (so you see the judge being strict AND lenient)

Usage:
  python scripts/stage8_judge_check.py --extract
      Writes outputs/results/judge_check_sheet.md — print this or open on
      a second screen while scoring.

  python scripts/stage8_judge_check.py --score
      Interactive: shows each question, asks for your 1-5 score.

  python scripts/stage8_judge_check.py --report
      Compares your scores to the judge's and writes
      outputs/results/judge_check_report.md — paste into paper.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CKPT_PATH = ROOT / "outputs" / "results" / "stage8_checkpoint.json"
SHEET_PATH = ROOT / "outputs" / "results" / "judge_check_sheet.md"
SCORES_PATH = ROOT / "outputs" / "results" / "judge_check_scores.json"
REPORT_PATH = ROOT / "outputs" / "results" / "judge_check_report.md"

SYSTEM_LABEL = {"v1_naive": "V1", "v2_stage5": "V2", "v3_crag": "V3"}


# ---------------------------------------------------------------------------
#  Deterministic 10-question selection
# ---------------------------------------------------------------------------
def select_10(ckpt: dict) -> list[dict]:
    """Pick 10 records covering all 3 systems, both types, high and low scores."""
    picks: list[dict] = []

    def add(system: str, qtype: str | None = None, low: bool | None = None,
            exclude_qids: set | None = None) -> None:
        exclude_qids = exclude_qids or set()
        candidates = [
            r for r in ckpt.get(system, [])
            if r.get("correctness_score") is not None
            and r["qid"] not in exclude_qids
            and (qtype is None or r.get("type") == qtype)
        ]
        if low is True:
            candidates = [r for r in candidates if r["correctness_score"] <= 3]
        elif low is False:
            candidates = [r for r in candidates if r["correctness_score"] >= 4]
        if candidates:
            # Sort for deterministic pick
            picks.append(sorted(candidates, key=lambda r: r["qid"])[0])

    used: set = set()

    # V1 — 3 questions (naive fails most; pick low/high/mid)
    add("v1_naive", "answerable", low=True, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v1_naive", "answerable", low=False, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v1_naive", "answerable", None, exclude_qids=used); used.add(picks[-1]["qid"])

    # V2 — 3 questions (baseline RAG; verify judge is fair)
    add("v2_stage5", "answerable", low=False, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v2_stage5", "answerable", low=True, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v2_stage5", "tool", low=False, exclude_qids=used); used.add(picks[-1]["qid"])

    # V3 — 4 questions (CRAG; verify improvement holds up)
    add("v3_crag", "answerable", low=False, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v3_crag", "answerable", low=True, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v3_crag", "tool", low=False, exclude_qids=used); used.add(picks[-1]["qid"])
    add("v3_crag", "answerable", None, exclude_qids=used)

    return picks[:10]


# ---------------------------------------------------------------------------
#  Phase 1 — extract sheet
# ---------------------------------------------------------------------------
def extract_sheet() -> list[dict]:
    if not CKPT_PATH.exists():
        print(f"Missing {CKPT_PATH}. Run Stage 8 first.")
        sys.exit(1)

    ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
    picks = select_10(ckpt)

    if len(picks) < 10:
        print(f"Only found {len(picks)} candidate records. Need 10. "
              "Have you finished Stage 8 for all three systems?")
        sys.exit(1)

    lines: list[str] = []
    lines.append("# Manual Judge Verification Sheet\n")
    lines.append("**Instructions**: For each question below, read the question, "
                 "reference answer, and model answer. Assign your own correctness "
                 "score **1–5** using the same rubric the LLM judge uses:\n")
    lines.append("**Rubric (from project spec)**\n")
    lines.append("- 5 = fully correct\n- 4 = mostly correct\n"
                 "- 3 = partially correct\n- 2 = largely incorrect\n"
                 "- 1 = completely wrong or irrelevant\n")

    for i, r in enumerate(picks, start=1):
        sys_label = SYSTEM_LABEL.get(r["system"], r["system"])
        lines.append(f"\n---\n\n## Question {i}\n")
        lines.append(f"**System**: {sys_label}  ")
        lines.append(f"**QID**: {r['qid']}  ")
        lines.append(f"**Type**: {r['type']}\n")
        lines.append(f"**Question**: {r['question']}\n")
        ref = r.get("reference_answer") or "*(see tool result below)*"
        lines.append(f"**Reference answer**: {ref}\n")
        if r.get("type") == "tool":
            lines.append(f"**Expected tool value**: `{r.get('expected_value')}`\n")
        lines.append(f"**Model answer**: {r['answer']}\n")
        lines.append("**Judge score**: "
                     f"`{r.get('correctness_score')}`  "
                     f"**Judge reason**: *{r.get('correctness_reason') or '(none)'}*\n")
        lines.append("**Your score (1–5)**: _______  "
                     "**Your note**: ___________________________\n")

    SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
    SHEET_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Sheet written: {SHEET_PATH}")
    print(f"Open it, read each question, and note your 1–5 score on paper.")
    print(f"Then run:  python scripts/stage8_judge_check.py --score")
    return picks


# ---------------------------------------------------------------------------
#  Phase 2 — interactive scoring
# ---------------------------------------------------------------------------
def score_interactive() -> None:
    if not SHEET_PATH.exists():
        print(f"Run --extract first to generate {SHEET_PATH}.")
        sys.exit(1)

    # Reload the same 10 picks (deterministic)
    ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
    picks = select_10(ckpt)

    print("=" * 70)
    print("Manual judge verification — score each of the 10 questions")
    print("=" * 70)
    print("The question, reference, and model answer are shown. Judge score "
          "will be revealed AFTER you enter yours (to avoid bias).\n")

    results: list[dict] = []
    for i, r in enumerate(picks, start=1):
        sys_label = SYSTEM_LABEL.get(r["system"], r["system"])
        print("\n" + "-" * 70)
        print(f"Question {i}/10  —  {sys_label}  {r['qid']}  ({r['type']})")
        print("-" * 70)
        print(f"Q: {r['question']}\n")
        ref = r.get("reference_answer") or f"(tool value = {r.get('expected_value')})"
        print(f"Reference: {ref}\n")
        print(f"Model answer: {r['answer']}\n")

        while True:
            raw = input("Your score (1–5): ").strip()
            try:
                s = int(raw)
                if 1 <= s <= 5:
                    break
                print("  Must be 1–5.")
            except ValueError:
                print("  Enter a number 1–5.")

        note = input("Your note (optional, Enter to skip): ").strip()

        judge_score = r.get("correctness_score")
        print(f"\n  Judge score: {judge_score}")
        print(f"  Judge reason: {r.get('correctness_reason') or '(none)'}")
        print(f"  Match: {'YES' if s == judge_score else 'NO'}")

        results.append({
            "i": i,
            "system": r["system"],
            "qid": r["qid"],
            "type": r["type"],
            "my_score": s,
            "judge_score": judge_score,
            "my_note": note,
            "judge_reason": r.get("correctness_reason"),
            "exact_match": s == judge_score,
            "within_1": abs(s - judge_score) <= 1 if judge_score else False,
        })

    SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCORES_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nScores saved: {SCORES_PATH}")
    print("Run:  python scripts/stage8_judge_check.py --report")


# ---------------------------------------------------------------------------
#  Phase 3 — report agreement
# ---------------------------------------------------------------------------
def write_report() -> None:
    if not SCORES_PATH.exists():
        print(f"No scores found at {SCORES_PATH}. Run --score first.")
        sys.exit(1)

    scores = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
    exact = sum(1 for s in scores if s["exact_match"])
    within1 = sum(1 for s in scores if s["within_1"])
    n = len(scores)

    lines: list[str] = []
    lines.append("# Judge Verification Report\n")
    lines.append("## Summary\n")
    lines.append(f"**Questions checked**: {n}")
    lines.append(f"**Exact agreement (my score == judge score)**: "
                 f"{exact}/{n} = {exact/n:.0%}")
    lines.append(f"**Within-1 agreement (|Δ| ≤ 1)**: "
                 f"{within1}/{n} = {within1/n:.0%}\n")
    lines.append("**Interpretation**: For academic evaluation, "
                 "within-1 agreement ≥ 80% is considered evidence that the "
                 "LLM judge is reliable. "
                 f"We observed {within1/n:.0%}.\n")

    lines.append("## Per-question results\n")
    lines.append("| # | System | QID | Type | My score | Judge score | Match | Note |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in scores:
        mark = "✓" if s["exact_match"] else ("~" if s["within_1"] else "✗")
        note = (s.get("my_note") or "").replace("|", "/").replace("\n", " ")[:40]
        lines.append(
            f"| {s['i']} | {SYSTEM_LABEL.get(s['system'], s['system'])} | "
            f"{s['qid']} | {s['type']} | {s['my_score']} | "
            f"{s['judge_score']} | {mark} | {note} |"
        )

    lines.append("\n## Notes on disagreements\n")
    disagreements = [s for s in scores if not s["exact_match"]]
    if not disagreements:
        lines.append("*No disagreements — full agreement on all 10 questions.*")
    else:
        for s in disagreements:
            lines.append(f"\n### Q{s['i']}: {SYSTEM_LABEL.get(s['system'], s['system'])} {s['qid']}")
            lines.append(f"- My score: **{s['my_score']}**")
            lines.append(f"- Judge score: **{s['judge_score']}**")
            if s.get("judge_reason"):
                lines.append(f"- Judge reason: *{s['judge_reason']}*")
            if s.get("my_note"):
                lines.append(f"- My note: {s['my_note']}")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Report written: {REPORT_PATH}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", action="store_true")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()

    if args.extract:
        extract_sheet()
    elif args.score:
        score_interactive()
    elif args.report:
        write_report()
    else:
        parser.print_help()