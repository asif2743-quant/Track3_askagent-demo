"""
Stage 7 — Build the 30-question evaluation test set.

  18 answerable questions across the four citizen-service categories
   8 tool questions (fee_calculator x 6, processing_date_calculator x 2)
   4 unanswerable questions (2 out_of_scope + 2 in_scope_not_in_corpus)

For tool questions, expected_value is computed at build time by calling the
real tool, so the test set is always in sync with src/tools.py. For
answerable questions, reference_answer is a human-written accurate answer
with expected_doc_ids for recall@k in Stage 8.

Outputs:
  data/processed/test_set.jsonl
  notebooks/Stage7_Test_Set.ipynb

Run from project root:
  python scripts/stage7_build_testset.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import (
    PROCESSED_DIR,
    TEST_SET_SIZE,
    TOOL_QUESTIONS,
    UNANSWERABLE_QUESTIONS,
)
from src.tools import fee_calculator, processing_date_calculator

OUT_PATH = PROCESSED_DIR / "test_set.jsonl"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage7_Test_Set.ipynb"


# ===========================================================================
#  Answerable questions (18)
# ===========================================================================
ANSWERABLE: list[dict] = [
    # --- Passport (5) ---
    {
        "category": "passport",
        "question": "What is the normal-service fee for a 36-page, 5-year e-passport in Pakistan?",
        "reference_answer": "The normal-service fee for a 36-page, 5-year e-passport is Rs 9,000 [PASS-001].",
        "expected_doc_ids": ["PASS-001"],
        "expected_keywords": ["9,000", "9000"],
    },
    {
        "category": "passport",
        "question": "What documents must an adult applicant bring to renew a Pakistani passport?",
        "reference_answer": (
            "An adult renewal applicant must bring the original valid CNIC or NICOP plus a "
            "photocopy, the existing passport (even if expired), and the paid PSID receipt "
            "for the passport fee [PASS-002]."
        ),
        "expected_doc_ids": ["PASS-002"],
        "expected_keywords": ["cnic", "psid"],
    },
    {
        "category": "passport",
        "question": "How many working days does a normal e-passport application take in Pakistan?",
        "reference_answer": "Normal e-passport applications are completed in 21 working days [PASS-004].",
        "expected_doc_ids": ["PASS-004"],
        "expected_keywords": ["21 working days", "21"],
    },
    {
        "category": "passport",
        "question": "How can I check the status of my Pakistani passport application?",
        "reference_answer": (
            "You can send your CNIC number by SMS to 9988, or open tracking.dgip.gov.pk "
            "and enter your CNIC or token number [PASS-005]."
        ),
        "expected_doc_ids": ["PASS-005"],
        "expected_keywords": ["9988", "tracking.dgip.gov.pk"],
    },
    {
        "category": "passport",
        "question": "Can a child under 18 get a Pakistani passport, and what documents are needed?",
        "reference_answer": (
            "Yes. A child under 18 needs a B-Form or Child Registration Certificate (CRC), "
            "both parents' original CNICs, and must be present in person at the passport "
            "office for biometrics [PASS-006]."
        ),
        "expected_doc_ids": ["PASS-006"],
        "expected_keywords": ["b-form", "both parents"],
    },
    # --- CNIC (4) ---
    {
        "category": "cnic",
        "question": "What is the fee for a Smart NIC in the normal tier in Pakistan?",
        "reference_answer": "The fee for a Smart NIC in the normal tier is Rs 750 [CNIC-001].",
        "expected_doc_ids": ["CNIC-001"],
        "expected_keywords": ["750", "rs 750"],
    },
    {
        "category": "cnic",
        "question": "What services can I access through the PakID app for CNIC?",
        "reference_answer": (
            "The PakID app supports CNIC renewal, modification of printed fields, reprint "
            "after loss or damage, starting a first CNIC (finished in person at a NADRA "
            "centre), and cancellation of a deceased person's CNIC [CNIC-003]."
        ),
        "expected_doc_ids": ["CNIC-003"],
        "expected_keywords": ["renewal", "modification"],
    },
    {
        "category": "cnic",
        "question": "How do I change the address on my CNIC in Pakistan?",
        "reference_answer": (
            "You can update the CNIC address at a NADRA registration centre or through the "
            "PakID app, submitting proof of residence such as a tenancy agreement or utility "
            "bill for the new address [CNIC-004]."
        ),
        "expected_doc_ids": ["CNIC-004"],
        "expected_keywords": ["proof of residence", "nadra"],
    },
    {
        "category": "cnic",
        "question": "What are the NICOP fees for Zone A applicants?",
        "reference_answer": (
            "Zone A NICOP fees are USD 39 for the normal tier, USD 57 for urgent, and USD 75 "
            "for executive [CNIC-007]."
        ),
        "expected_doc_ids": ["CNIC-007"],
        "expected_keywords": ["zone a", "usd 39"],
    },
    # --- Driving licence (5) ---
    {
        "category": "driving_license",
        "question": "What is the fee for a Punjab learner driving permit per category?",
        "reference_answer": "A Punjab learner driving permit costs Rs 500 per category [DL-001].",
        "expected_doc_ids": ["DL-001"],
        "expected_keywords": ["500"],
    },
    {
        "category": "driving_license",
        "question": "How many days must I hold a learner permit before the Punjab driving test?",
        "reference_answer": (
            "Punjab requires you to hold the learner permit for at least 42 days before the "
            "driving test [DL-004]."
        ),
        "expected_doc_ids": ["DL-004"],
        "expected_keywords": ["42 days", "42"],
    },
    {
        "category": "driving_license",
        "question": "What is the total fee for a 1-year permanent car licence in Punjab?",
        "reference_answer": (
            "The total is Rs 1,980: Rs 150 driving test fee + Rs 1,350 licence fee + Rs 480 "
            "courier [DL-003]."
        ),
        "expected_doc_ids": ["DL-003"],
        "expected_keywords": ["1,980", "1980"],
    },
    {
        "category": "driving_license",
        "question": "What is the fee for an International Driving Permit for a car in Punjab?",
        "reference_answer": (
            "A car IDP in Punjab costs Rs 1,350 per year, plus Rs 480 for courier delivery "
            "[DL-007]."
        ),
        "expected_doc_ids": ["DL-007"],
        "expected_keywords": ["1,350", "1350"],
    },
    {
        "category": "driving_license",
        "question": "How can I verify a Punjab driving licence online?",
        "reference_answer": (
            "Open dlims.punjab.gov.pk/verify and enter your CNIC number plus your licence "
            "number or date of birth [DL-009]."
        ),
        "expected_doc_ids": ["DL-009"],
        "expected_keywords": ["dlims.punjab.gov.pk", "verify"],
    },
    # --- Tax (4) ---
    {
        "category": "tax",
        "question": "What is the deadline for filing the income tax return for Tax Year 2026 in Pakistan?",
        "reference_answer": "The deadline for individuals and AOPs is 31 October 2026 [TAX-001].",
        "expected_doc_ids": ["TAX-001"],
        "expected_keywords": ["31 october 2026", "31 october"],
    },
    {
        "category": "tax",
        "question": "What penalty applies under section 182 for late filing of the income tax return?",
        "reference_answer": (
            "Section 182 imposes the higher of 0.1% of the tax per day or Rs 1,000 per day, "
            "with a minimum of Rs 10,000 (salaried) or Rs 50,000 (others), capped at 200% of "
            "the tax payable [TAX-006]."
        ),
        "expected_doc_ids": ["TAX-006"],
        "expected_keywords": ["section 182", "0.1"],
    },
    {
        "category": "tax",
        "question": "What is the ATL surcharge under section 182A for an individual in Tax Year 2026?",
        "reference_answer": (
            "The section 182A ATL surcharge for an individual is Rs 25,000, and Rs 50,000 "
            "for an AOP, and Rs 100,000 for a company [TAX-007]."
        ),
        "expected_doc_ids": ["TAX-007"],
        "expected_keywords": ["25,000", "25000"],
    },
    {
        "category": "tax",
        "question": "Who must file an income tax return for Tax Year 2026 in Pakistan?",
        "reference_answer": (
            "You must file if your income exceeds the taxable threshold, if you hold an NTN, "
            "if you own immovable property, a vehicle over 1000cc, or foreign assets, if you "
            "want a tax refund or adjustment, or if you want ATL status [TAX-008]."
        ),
        "expected_doc_ids": ["TAX-008"],
        "expected_keywords": ["ntn", "threshold"],
    },
]


# ===========================================================================
#  Tool questions (8) — expected_value computed at build time
# ===========================================================================
TOOL_CASES: list[dict] = [
    {
        "question": "What is the fee for a 72-page, 10-year e-passport with urgent processing?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "passport", "pages": 72,
                      "validity_years": 10, "processing": "urgent"},
        "expected_keywords": ["40,500", "40500"],
    },
    {
        "question": "What is the fee for a 36-page, 10-year e-passport in the urgent tier?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "passport", "pages": 36,
                      "validity_years": 10, "processing": "urgent"},
        "expected_keywords": ["22,500", "22500"],
    },
    {
        "question": "What is the fee for a standard CNIC renewal in the urgent tier?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "cnic", "card_type": "standard_cnic",
                      "service_type": "renewal", "speed": "urgent"},
        "expected_keywords": ["1,150", "1150"],
    },
    {
        "question": "What is the NICOP fee for a Zone B application in the executive tier?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "nicop", "zone": "zone_b", "speed": "executive"},
        "expected_keywords": ["usd 40", "40 usd"],
    },
    {
        "question": "What is the total fee for a 5-year permanent motorcycle licence in Punjab?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "driving_license", "province": "punjab",
                      "vehicle": "motorcycle", "licence_type": "permanent",
                      "validity_years": 5},
        "expected_keywords": ["2,780", "2780"],
    },
    {
        "question": "What is the fee for an International Driving Permit for a rickshaw for 3 years?",
        "tool_name": "fee_calculator",
        "tool_args": {"service": "idp", "vehicle": "rickshaw", "years": 3},
        "expected_keywords": ["1,680", "1680"],
    },
    {
        "question": "If I apply for an e-passport on 2026-11-16 with normal processing, when will it be ready?",
        "tool_name": "processing_date_calculator",
        "tool_args": {"start_date": "2026-11-16", "service": "passport",
                      "processing_mode": "normal"},
        "expected_keywords": ["2026-12-15", "december 15"],
    },
    {
        "question": "If I apply for an e-passport on 2026-12-01 with urgent processing, when will it be ready?",
        "tool_name": "processing_date_calculator",
        "tool_args": {"start_date": "2026-12-01", "service": "passport",
                      "processing_mode": "urgent"},
        "expected_keywords": ["2026-12-08", "december 8"],
    },
]


# ===========================================================================
#  Unanswerable questions (4)
# ===========================================================================
UNANSWERABLE: list[dict] = [
    {
        "category": "out_of_scope",
        "question": "What is the current weather in Lahore today?",
        "reason": "Weather is not a Pakistani citizen service.",
    },
    {
        "category": "out_of_scope",
        "question": "What is the fee for a Pakistani business visa?",
        "reason": "Visas are issued by embassies/immigration, not covered by this corpus.",
    },
    {
        "category": "in_scope_not_in_corpus",
        "question": "What is the deadline for filing a sales tax return in Pakistan?",
        "reason": "Only income tax is covered; sales tax filing is a different FBR scheme.",
    },
    {
        "category": "in_scope_not_in_corpus",
        "question": "What is the fee for property registration in Lahore?",
        "reason": "Property registration is a provincial land-records service, not covered.",
    },
]


# ===========================================================================
#  Build
# ===========================================================================
def _compute_tool_result(tool_name: str, tool_args: dict) -> dict:
    if tool_name == "processing_date_calculator":
        return processing_date_calculator(**tool_args)
    return fee_calculator(**tool_args)


def _reference_for_tool(tool_name: str, result: dict) -> str:
    if tool_name == "fee_calculator":
        if not result.get("ok"):
            return f"Tool error: {result.get('error')}"
        cur = result.get("currency", "PKR")
        return f"{cur} {result['total']:,}"
    if not result.get("ok"):
        return f"Tool error: {result.get('error')}"
    return result.get("completion_date", "")


def _expected_value(tool_name: str, result: dict):
    if not result.get("ok"):
        return None
    if tool_name == "fee_calculator":
        return result.get("total")
    return result.get("completion_date")


def build_records() -> list[dict]:
    records: list[dict] = []
    n = 0

    for q in ANSWERABLE:
        n += 1
        records.append({
            "qid": f"Q{n:03d}",
            "type": "answerable",
            "category": q["category"],
            "question": q["question"],
            "reference_answer": q["reference_answer"],
            "expected_doc_ids": q["expected_doc_ids"],
            "expected_keywords": q["expected_keywords"],
        })

    for q in TOOL_CASES:
        n += 1
        result = _compute_tool_result(q["tool_name"], q["tool_args"])
        records.append({
            "qid": f"Q{n:03d}",
            "type": "tool",
            "category": "tool",
            "question": q["question"],
            "reference_answer": _reference_for_tool(q["tool_name"], result),
            "tool_name": q["tool_name"],
            "tool_args": q["tool_args"],
            "expected_value": _expected_value(q["tool_name"], result),
            "expected_keywords": q["expected_keywords"],
        })

    for q in UNANSWERABLE:
        n += 1
        records.append({
            "qid": f"Q{n:03d}",
            "type": "unanswerable",
            "category": q["category"],
            "question": q["question"],
            "reference_answer": "",
            "reason": q["reason"],
        })

    return records


def write_testset(records: list[dict]) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def validate(records: list[dict]) -> dict:
    print("\nValidation")
    print("-" * 60)
    errors: list[str] = []

    if len(records) != TEST_SET_SIZE:
        errors.append(f"Expected {TEST_SET_SIZE} questions, got {len(records)}.")

    counts = Counter(r["type"] for r in records)
    if counts.get("tool", 0) != TOOL_QUESTIONS:
        errors.append(f"Expected {TOOL_QUESTIONS} tool questions, got {counts.get('tool', 0)}.")
    if counts.get("unanswerable", 0) != UNANSWERABLE_QUESTIONS:
        errors.append(f"Expected {UNANSWERABLE_QUESTIONS} unanswerable, "
                      f"got {counts.get('unanswerable', 0)}.")
    if counts.get("answerable", 0) != TEST_SET_SIZE - TOOL_QUESTIONS - UNANSWERABLE_QUESTIONS:
        errors.append(f"Expected {TEST_SET_SIZE - TOOL_QUESTIONS - UNANSWERABLE_QUESTIONS} "
                      f"answerable, got {counts.get('answerable', 0)}.")

    qids = [r["qid"] for r in records]
    if len(set(qids)) != len(qids):
        errors.append(f"Duplicate qids: {[k for k, v in Counter(qids).items() if v > 1]}")

    for r in records:
        if r["type"] == "answerable":
            if not r.get("reference_answer"):
                errors.append(f"{r['qid']}: answerable missing reference_answer")
            if not r.get("expected_doc_ids"):
                errors.append(f"{r['qid']}: answerable missing expected_doc_ids")
        elif r["type"] == "tool":
            if not r.get("tool_name") or not r.get("tool_args"):
                errors.append(f"{r['qid']}: tool missing tool_name or tool_args")
            if r.get("expected_value") is None:
                errors.append(f"{r['qid']}: tool expected_value is None — tool call failed")
        elif r["type"] == "unanswerable":
            if not r.get("reason"):
                errors.append(f"{r['qid']}: unanswerable missing reason")

    if errors:
        print("FAILED")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)

    cat_counts = Counter(r["category"] for r in records
                         if r["type"] == "answerable")
    print(f"  [OK] total = {len(records)}")
    print(f"  [OK] answerable = {counts['answerable']} (18)")
    print(f"  [OK] tool = {counts['tool']} (8)")
    print(f"  [OK] unanswerable = {counts['unanswerable']} (4)")
    print(f"  [OK] answerable by category = {dict(cat_counts)}")
    print(f"  [OK] no duplicate qids")
    print("  [OK] every record has required fields")
    print("-" * 60)
    return {
        "total": len(records),
        "counts": dict(counts),
        "categories": dict(cat_counts),
    }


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
# Stage 7 — Test Set (30 questions)

Builds `data/processed/test_set.jsonl` with:

- **18 answerable** questions across passport, cnic, driving_license, tax
- **8 tool** questions (fee_calculator × 6, processing_date_calculator × 2)
- **4 unanswerable** (2 out_of_scope + 2 in_scope_not_in_corpus)

For tool questions, `expected_value` is computed at build time by calling
the real tool, so the test set is always in sync with `src/tools.py`.
Stage 8 uses this file to run V1 (no retrieval), V2 (Stage 5), V3 (Stage 6 CRAG).
"""

    root = """\
from pathlib import Path
import os, sys, json

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    build_md = "## 1. Build, validate, and write the test set"
    build = """\
from scripts.stage7_build_testset import (
    build_records, validate, write_testset, OUT_PATH,
)

records = build_records()
summary = validate(records)
write_testset(records)
print('Written:', OUT_PATH)
summary
"""

    show_md = "## 2. Show all 30 questions (grouped)"
    show = """\
from collections import defaultdict

by_type = defaultdict(list)
for r in records:
    by_type[r['type']].append(r)

for t in ('answerable', 'tool', 'unanswerable'):
    print(f"\\n=== {t.upper()} ({len(by_type[t])}) ===")
    for r in by_type[t]:
        print(f"  {r['qid']}  [{r['category']:<22}] {r['question']}")
"""

    sample_md = "## 3. Full record for Q001, Q019, Q027"
    sample = """\
for qid in ('Q001', 'Q019', 'Q027'):
    r = next(x for x in records if x['qid'] == qid)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    print('-' * 60)
"""

    integrity_md = "## 4. Integrity: tool expected_values are in sync"
    integrity = """\
from src.tools import fee_calculator, processing_date_calculator

for r in records:
    if r['type'] != 'tool':
        continue
    if r['tool_name'] == 'fee_calculator':
        got = fee_calculator(**r['tool_args'])
        val = got.get('total')
    else:
        got = processing_date_calculator(**r['tool_args'])
        val = got.get('completion_date')
    ok = (val == r['expected_value'])
    print(f"  {r['qid']}  {'OK' if ok else 'MISMATCH'}  expected={r['expected_value']} got={val}")
"""

    reload_md = "## 5. Confirm the file round-trips cleanly"
    reload = """\
with open('data/processed/test_set.jsonl', encoding='utf-8') as f:
    loaded = [json.loads(line) for line in f if line.strip()]

assert len(loaded) == len(records), f"Length mismatch: {len(loaded)} vs {len(records)}"
assert [r['qid'] for r in loaded] == [r['qid'] for r in records]
print('Round-trip OK:', len(loaded), 'records')
print('First three qids:', [r['qid'] for r in loaded[:3]])
print('Last three qids:', [r['qid'] for r in loaded[-3:]])
"""

    checklist_md = """\
## Stage 7 checklist

- [ ] 30 records total
- [ ] 18 answerable + 8 tool + 4 unanswerable
- [ ] 5 passport + 4 cnic + 5 driving_license + 4 tax (answerable)
- [ ] Every tool question's `expected_value` matches a fresh tool call
- [ ] Every answerable question has `reference_answer` and `expected_doc_ids`
- [ ] Every unanswerable has a `reason`
- [ ] `data/processed/test_set.jsonl` round-trips

## Handoff to Stage 8

Stage 8 reads `data/processed/test_set.jsonl` and runs three systems:

- **V1 (naive baseline)** — no retrieval, answer straight from the LLM
- **V2 (Stage 5)** — the full LangGraph agent
- **V3 (Stage 6 CRAG)** — the corrective variant

Metrics: recall@k (answerable), correctness (LLM judge 1–5), faithfulness
(LLM judge 1–5), exact-match on tool questions, refusal accuracy on
unanswerable questions.
"""

    cells = [
        _md("s7-intro", intro),
        _code("s7-root", root),
        _md("s7-build-md", build_md),
        _code("s7-build", build),
        _md("s7-show-md", show_md),
        _code("s7-show", show),
        _md("s7-sample-md", sample_md),
        _code("s7-sample", sample),
        _md("s7-integrity-md", integrity_md),
        _code("s7-integrity", integrity),
        _md("s7-reload-md", reload_md),
        _code("s7-reload", reload),
        _md("s7-checklist", checklist_md),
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
    print("Stage 7 — Build 30-question test set")
    print("=" * 70)

    records = build_records()
    summary = validate(records)
    write_testset(records)
    print(f"Written: {OUT_PATH}")

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total questions         : {summary['total']}")
    print(f"  Answerable            : {summary['counts'].get('answerable', 0)}")
    print(f"  Tool                  : {summary['counts'].get('tool', 0)}")
    print(f"  Unanswerable          : {summary['counts'].get('unanswerable', 0)}")
    print(f"Answerable by category  : {summary['categories']}")
    print("=" * 70)

    payload = {
        "stage": 7,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "summary": summary,
        "records": records,
    }
    results_path = ROOT / "outputs" / "results" / "stage7_test_set.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Results saved: {results_path}")
    return payload


if __name__ == "__main__":
    run_all()
    nb = write_notebook()
    print(f"Notebook written: {nb}")
    print("Stage 7 complete. Open notebooks/Stage7_Test_Set.ipynb")