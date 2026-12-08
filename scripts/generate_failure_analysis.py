"""
Auto-generate the skeleton for the '3 failure cases' section of Part D.

Picks three failure cases that teach different lessons:
  Case 1 — V1 naive hallucination (parametric memory is unreliable)
  Case 2 — V2 partial answer (chunk-based retrieval misses a fact)
  Case 3 — V3 judge sensitivity (correct answer scored low)

Writes report/failure_analysis.md with the raw data filled in. You add
1-2 paragraphs of analysis under each case.

Usage:
  python scripts/generate_failure_analysis.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CKPT_PATH = ROOT / "outputs" / "results" / "stage8_checkpoint.json"
OUT_PATH = ROOT / "report" / "failure_analysis.md"

CASES = [
    {
        "system": "v1_naive",
        "qid": "Q001",
        "title": "V1 hallucination on passport fee (Q001)",
        "why_heading": "Why this is a failure",
        "why_hint": (
            "V1 has no retrieval. The LLM answered from parametric memory, "
            "which held an outdated / incorrect figure (PKR 5,000 vs the "
            "corpus value Rs 9,000). This is the canonical 'LLM does not know "
            "specific current facts' failure and is the main motivation for "
            "building the retrieval pipeline in V2/V3."
        ),
        "lesson_hint": (
            "Specific numeric facts (fees, deadlines, form names) must come "
            "from the corpus, not from the model's memory. Even a large "
            "model produces confidently wrong numbers for jurisdictional "
            "specifics."
        ),
    },
    {
        "system": "v2_stage5",
        "qid": "Q013",
        "title": "V2 partial answer on IDP fee (Q013)",
        "why_heading": "Why this is a failure",
        "why_hint": (
            "V2 retrieved the IDP fee (Rs 1,350 per year) but omitted the "
            "Rs 480 courier charge, so the total (Rs 1,830) is understated. "
            "The chunk that was retrieved contained the per-year fee but not "
            "the courier line. This is the classic chunk-based retrieval "
            "limitation: the fact is split across chunk boundaries and only "
            "one chunk made the top-k."
        ),
        "lesson_hint": (
            "Answering a compound-fee question requires synthesising facts "
            "that may live in different chunks. Either larger chunks, or "
            "retrieving more chunks, or a query rewrite that names 'courier' "
            "would fix it. V3's corrective path (stochastic rewrite) fixed it "
            "on this run — see case 3."
        ),
    },
    {
        "system": "v3_crag",
        "qid": "Q023",
        "title": "V3 judge sensitivity despite correct answer (Q023)",
        "why_heading": "Why this is a failure",
        "why_hint": (
            "V3 answered Rs 2,780 correctly (tool_em = True), but the LLM "
            "judge scored correctness 3/5 instead of 5/5. V2 produced the "
            "same correct number and scored 5/5. The V3 answer was longer "
            "(retried once → 54s vs 38s) and the extra prose likely confused "
            "the judge. This is an evaluation-side failure, not a "
            "pipeline-side one."
        ),
        "lesson_hint": (
            "LLM-as-judge is sensitive to answer formatting, not just "
            "correctness. Long answers with hedges or extra context can score "
            "lower than a terse correct answer. Mitigation: style constraints "
            "on the answer node, or judge prompts that emphasise extracting "
            "the number first. We report this openly because it affects the "
            "V3 vs V2 correctness comparison."
        ),
    },
]


def build_case(case: dict, ckpt: dict) -> dict:
    system = case["system"]
    qid = case["qid"]
    matches = [r for r in ckpt.get(system, []) if r["qid"] == qid]
    record = matches[0] if matches else None
    return {**case, "record": record}


def render(cases: list[dict]) -> str:
    lines: list[str] = []
    lines.append("# Part D — Failure Case Analysis\n")
    lines.append("*Three failure cases demonstrating distinct failure modes.*\n")

    for i, c in enumerate(cases, start=1):
        r = c["record"] or {}
        lines.append(f"\n---\n\n## Case {i}: {c['title']}\n")
        lines.append(f"**System**: {c['system']}  ")
        lines.append(f"**QID**: {c['qid']}  ")
        lines.append(f"**Type**: {r.get('type')}  ")
        lines.append(f"**Judge correctness score**: {r.get('correctness_score')}  ")
        lines.append(f"**Faithfulness score**: {r.get('faithfulness_score')}  ")
        if r.get("type") == "tool":
            lines.append(f"**Tool EM**: {r.get('tool_exact_match')}  ")
        lines.append("")
        lines.append(f"**Question**: {r.get('question', '')}\n")
        lines.append(f"**Reference answer**: {r.get('reference_answer', '')}\n")
        if r.get("type") == "tool":
            lines.append(f"**Expected tool value**: `{r.get('expected_value')}`\n")
        lines.append(f"**Model answer**: {r.get('answer', '')}\n")
        lines.append(f"**Judge reason**: *{r.get('correctness_reason') or '(none)'}*\n")
        lines.append(f"\n### {c['why_heading']}\n")
        lines.append(f"{c['why_hint']}\n")
        lines.append("\n### What we learned\n")
        lines.append(f"{c['lesson_hint']}\n")
        lines.append("\n### Student analysis (expand to 2–3 sentences)\n")
        lines.append("*(Write 2–3 sentences here connecting this case to the "
                     "overall V1 → V2 → V3 narrative: how does this failure "
                     "motivate the next system, or what does it reveal about "
                     "the evaluation?)*\n")

    lines.append("\n---\n")
    lines.append("**Cross-case summary**: These three cases show the "
                 "progression from **(1) parametric memory fails on specific "
                 "facts**, to **(2) retrieval solves most of it but chunks "
                 "boundary-split facts**, to **(3) the judge itself introduces "
                 "scoring noise even when the pipeline is correct**. Each "
                 "level is a real bottleneck addressed by the next system or "
                 "acknowledged as a limitation of LLM evaluation.**\n")
    return "\n".join(lines)


def main() -> None:
    if not CKPT_PATH.exists():
        print(f"Missing {CKPT_PATH}. Run Stage 8 first.")
        sys.exit(1)

    ckpt = json.loads(CKPT_PATH.read_text(encoding="utf-8"))
    built = [build_case(c, ckpt) for c in CASES]

    missing = [c for c in built if c["record"] is None]
    if missing:
        print(f"Could not find records for: "
              f"{[(c['system'], c['qid']) for c in missing]}")
        print("Adjust CASES list at the top of this file if QIDs differ.")
        sys.exit(1)

    md = render(built)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(md, encoding="utf-8")
    print(f"Failure analysis written: {OUT_PATH}")
    print("\nOpen it, then expand the 'Student analysis' section under each "
          "case with 2–3 sentences in your own words.")


if __name__ == "__main__":
    main()