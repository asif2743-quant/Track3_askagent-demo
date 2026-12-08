"""
Stage 3 — Tools: fee calculator and processing-date calculator.

Runs a 26-case self-test covering every service and edge case, then writes
notebooks/Stage3_Tools.ipynb.

Run from project root:
  python scripts/stage3_tools.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

from src.tools import (
    fee_calculator,
    processing_date_calculator,
    tool_catalog,
)

NOTEBOOK_PATH = ROOT / "notebooks" / "Stage3_Tools.ipynb"


# ===========================================================================
#  Self-tests
# ===========================================================================

FEE_TESTS: list[dict] = [
    {"name": "passport 36/5/normal",  "args": {"service": "passport", "pages": 36, "validity_years": 5,  "processing": "normal"}, "expect": ("total", 9000)},
    {"name": "passport 36/5/urgent",  "args": {"service": "passport", "pages": 36, "validity_years": 5,  "processing": "urgent"}, "expect": ("total", 15000)},
    {"name": "passport 72/10/normal", "args": {"service": "passport", "pages": 72, "validity_years": 10, "processing": "normal"}, "expect": ("total", 24750)},
    {"name": "passport 72/10/urgent", "args": {"service": "passport", "pages": 72, "validity_years": 10, "processing": "urgent"}, "expect": ("total", 40500)},
    {"name": "passport 100/5/normal", "args": {"service": "passport", "pages": 100, "validity_years": 5, "processing": "normal"}, "expect": ("ok", False)},
    {"name": "passport 36/5/executive","args": {"service": "passport", "pages": 36, "validity_years": 5, "processing": "executive"}, "expect": ("ok", False)},

    {"name": "cnic smart_nic/normal",     "args": {"service": "cnic", "card_type": "smart_nic", "service_type": "renewal", "speed": "normal"},    "expect": ("total", 750)},
    {"name": "cnic smart_nic/urgent",     "args": {"service": "cnic", "card_type": "smart_nic", "service_type": "renewal", "speed": "urgent"},    "expect": ("total", 1500)},
    {"name": "cnic smart_nic/executive",  "args": {"service": "cnic", "card_type": "smart_nic", "service_type": "renewal", "speed": "executive"}, "expect": ("total", 2500)},
    {"name": "cnic standard_first/normal","args": {"service": "cnic", "card_type": "standard_cnic", "service_type": "first", "speed": "normal"},  "expect": ("total", 0)},
    {"name": "cnic standard_duplicate/urgent", "args": {"service": "cnic", "card_type": "standard_cnic", "service_type": "duplicate", "speed": "urgent"}, "expect": ("total", 1150)},

    {"name": "nicop zone_a/normal",    "args": {"service": "nicop", "zone": "zone_a", "speed": "normal"},    "expect": ("total", 39)},
    {"name": "nicop zone_b/executive", "args": {"service": "nicop", "zone": "zone_b", "speed": "executive"}, "expect": ("total", 40)},

    {"name": "punjab car 1yr",        "args": {"service": "driving_license", "province": "punjab", "vehicle": "car",        "validity_years": 1}, "expect": ("total", 1980)},
    {"name": "punjab car 3yr",        "args": {"service": "driving_license", "province": "punjab", "vehicle": "car",        "validity_years": 3}, "expect": ("total", 4680)},
    {"name": "punjab motorcycle 1yr", "args": {"service": "driving_license", "province": "punjab", "vehicle": "motorcycle", "validity_years": 1}, "expect": ("total", 980)},
    {"name": "punjab learner",        "args": {"service": "driving_license", "province": "punjab", "vehicle": "car", "licence_type": "learner"}, "expect": ("total", 500)},
    {"name": "sindh car 3yr",         "args": {"service": "driving_license", "province": "sindh", "vehicle": "car", "validity_years": 3},      "expect": ("total", 1413)},
    {"name": "sindh motorcycle 5yr",  "args": {"service": "driving_license", "province": "sindh", "vehicle": "motorcycle", "validity_years": 5}, "expect": ("total", 1113)},
    {"name": "sindh learner car",     "args": {"service": "driving_license", "province": "sindh", "vehicle": "car", "licence_type": "learner"}, "expect": ("total", 100)},

    {"name": "idp car 1yr",    "args": {"service": "idp", "vehicle": "car", "years": 1},      "expect": ("total", 1830)},
    {"name": "idp car 3yr",    "args": {"service": "idp", "vehicle": "car", "years": 3},      "expect": ("total", 4530)},
    {"name": "idp rickshaw 1yr","args": {"service": "idp", "vehicle": "rickshaw", "years": 1}, "expect": ("total", 880)},

    {"name": "unknown service", "args": {"service": "pension"}, "expect": ("ok", False)},
]


DATE_TESTS: list[dict] = [
    {"name": "passport normal 21 days from 2026-11-16",
     "args": {"start_date": "2026-11-16", "working_days": 21},
     "expect_completion": "2026-12-15"},
    {"name": "passport urgent 5 days from 2026-11-16",
     "args": {"start_date": "2026-11-16", "working_days": 5},
     "expect_completion": "2026-11-23"},
    {"name": "cross-year boundary",
     "args": {"start_date": "2026-12-15", "working_days": 21},
     "expect_completion": "2027-01-13"},
    {"name": "calendar days (include_weekends)",
     "args": {"start_date": "2026-11-16", "working_days": 21, "include_weekends": True},
     "expect_completion": "2026-12-07"},
    {"name": "lookup passport/normal 21 days",
     "args": {"start_date": "2026-11-16", "service": "passport", "processing_mode": "normal"},
     "expect_completion": "2026-12-15"},
    # CORRECTED: Mon 16 Nov + 9 working days = Fri 27 Nov (weekend 21-22 skipped)
    {"name": "lookup cnic smart_nic/executive 9 days",
     "args": {"start_date": "2026-11-16", "service": "cnic",
              "processing_mode": "executive", "subtype": "smart_nic"},
     "expect_completion": "2026-11-27"},
    # CORRECTED: Fri 6 Nov + 2 working days = Wed 11 Nov
    # (Sat 7, Sun 8 = weekend; Mon 9 = holiday; Tue 10 = 1; Wed 11 = 2)
    {"name": "holiday 2026-11-09 skipped",
     "args": {"start_date": "2026-11-06", "working_days": 2,
              "holidays": ["2026-11-09"]},
     "expect_completion": "2026-11-11"},
    {"name": "invalid date",
     "args": {"start_date": "not-a-date", "working_days": 5},
     "expect_ok": False},
    {"name": "negative working_days",
     "args": {"start_date": "2026-11-16", "working_days": -1},
     "expect_ok": False},
]


def run_fee_tests() -> tuple[int, int]:
    passed = failed = 0
    print("Fee calculator tests")
    print("-" * 70)
    for t in FEE_TESTS:
        result = fee_calculator(**t["args"])
        key, expected = t["expect"]
        actual = result.get(key)
        ok = actual == expected
        tag = "[OK]  " if ok else "[FAIL]"
        print(f"  {tag} {t['name']:<32} expected {key}={expected}, got {key}={actual}")
        if not ok and "error" in result:
            print(f"         error: {result['error']}")
        passed += ok
        failed += not ok
    return passed, failed


def run_date_tests() -> tuple[int, int]:
    passed = failed = 0
    print("\nProcessing-date calculator tests")
    print("-" * 70)
    for t in DATE_TESTS:
        result = processing_date_calculator(**t["args"])
        if "expect_ok" in t:
            ok = result.get("ok") == t["expect_ok"]
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {t['name']:<42} expected ok={t['expect_ok']}, got ok={result.get('ok')}")
        else:
            actual = result.get("completion_date")
            ok = actual == t["expect_completion"]
            print(f"  {'[OK]  ' if ok else '[FAIL]'} {t['name']:<42} expected {t['expect_completion']}, got {actual}")
        if not ok and "error" in result:
            print(f"         error: {result['error']}")
        passed += ok
        failed += not ok
    return passed, failed


def run_all_tests() -> dict:
    p1, f1 = run_fee_tests()
    p2, f2 = run_date_tests()
    total_passed = p1 + p2
    total_failed = f1 + f2
    print("-" * 70)
    print(f"RESULT: {total_passed} passed, {total_failed} failed "
          f"(out of {total_passed + total_failed})")
    return {"passed": total_passed, "failed": total_failed,
            "total": total_passed + total_failed}


# ===========================================================================
#  Notebook generator
# ===========================================================================

def _md_cell(cell_id: str, source: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {},
            "source": source.splitlines(keepends=True)}


def _code_cell(cell_id: str, source: str) -> dict:
    return {"cell_type": "code", "id": cell_id, "metadata": {},
            "execution_count": None, "outputs": [],
            "source": source.splitlines(keepends=True)}


def write_notebook() -> Path:
    intro_md = """\
# Stage 3 - Tools: Fee Calculator and Processing-Date Calculator

Two deterministic Python tools matching the Track 3 brief. Every fee is
sourced from the corpus (`PASS-001`, `CNIC-001`, `CNIC-007`, `DL-001`,
`DL-003`, `DL-006`, `DL-007`), so tool answers agree with RAG answers.

- **`fee_calculator(service, **params)`** — passport, CNIC, NICOP, driving
  licence (Punjab/Sindh), and International Driving Permit fees.
- **`processing_date_calculator(start_date, ...)`** — adds N working days
  (skips weekends and optional holidays) or does the lookup from
  `service` + `processing_mode`.

The notebook ends with a 26-case self-test, then prints the LLM-facing tool
catalogue for Stage 5.
"""

    root_cell = """\
from pathlib import Path
import os, sys, json

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    fee_demo_md = "## 1. Fee calculator — representative examples"
    fee_demo = """\
from src.tools import fee_calculator

examples = [
    ('Passport 36p/5y normal',  dict(service='passport', pages=36, validity_years=5, processing='normal')),
    ('Passport 72p/10y urgent', dict(service='passport', pages=72, validity_years=10, processing='urgent')),
    ('Smart NIC urgent',        dict(service='cnic', card_type='smart_nic', service_type='renewal', speed='urgent')),
    ('Standard CNIC first normal (free)', dict(service='cnic', card_type='standard_cnic', service_type='first', speed='normal')),
    ('NICOP Zone A executive',  dict(service='nicop', zone='zone_a', speed='executive')),
    ('Punjab car 1 year',       dict(service='driving_license', province='punjab', vehicle='car', validity_years=1)),
    ('Punjab car 3 years',      dict(service='driving_license', province='punjab', vehicle='car', validity_years=3)),
    ('Sindh car 3 years',       dict(service='driving_license', province='sindh', vehicle='car', validity_years=3)),
    ('Punjab learner permit',   dict(service='driving_license', province='punjab', vehicle='car', licence_type='learner')),
    ('IDP car 1 year',          dict(service='idp', vehicle='car', years=1)),
]

for name, args in examples:
    r = fee_calculator(**args)
    if r['ok']:
        print(f'{name:<36} {r["currency"]} {r["total"]:,}')
        for b in r['breakdown']:
            print(f'    - {b["item"]:<38} {b["amount"]:,}')
    else:
        print(f'{name:<36} ERROR: {r["error"]}')
"""

    price_list_md = "## 2. Fee calculator — price list mode (no parameters)"
    price_list = """\
r = fee_calculator('passport')
print('Passport options:')
for opt in r['options']:
    print(f"  {opt['pages']}-page {opt['validity_years']}-year {opt['processing']:<7} "
          f"PKR {opt['fee_pkr']:,}")

r2 = fee_calculator('cnic')
print()
print('CNIC options (first 6):')
for opt in r2['options'][:6]:
    print(f"  {opt['card_type']:<14} {opt['service_type']:<14} {opt['speed']:<10} "
          f"PKR {opt['fee_pkr']:,}")
"""

    date_demo_md = "## 3. Processing-date calculator"
    date_demo = """\
from src.tools import processing_date_calculator

r1 = processing_date_calculator('2026-11-16', working_days=21)
print('Normal passport, 21 working days from 2026-11-16:')
for k in ('completion_date', 'calendar_days_elapsed', 'weekends_skipped'):
    print(f'  {k}: {r1[k]}')

print()
r2 = processing_date_calculator('2026-11-16', working_days=5, include_weekends=True)
print('Urgent passport, 5 calendar days from 2026-11-16:')
for k in ('completion_date', 'calendar_days_elapsed'):
    print(f'  {k}: {r2[k]}')

print()
r3 = processing_date_calculator('2026-11-16', service='cnic', processing_mode='executive', subtype='smart_nic')
print('Smart NIC executive (lookup = 9 working days) from 2026-11-16:')
for k in ('completion_date', 'calendar_days_elapsed'):
    print(f'  {k}: {r3[k]}')

print()
r4 = processing_date_calculator('2026-11-06', working_days=2, holidays=['2026-11-09'])
print('2 working days from Fri 2026-11-06 with Mon 2026-11-09 as a holiday:')
print(f'  completion_date: {r4["completion_date"]}  (skips weekend + holiday)')
"""

    tests_md = "## 4. Self-tests (26 cases)"
    tests = """\
from scripts.stage3_tools import run_all_tests

summary = run_all_tests()
summary
"""

    schema_md = "## 5. Tool catalogue for Stage 5 (LLM schema)"
    schema = """\
from src.tools import tool_catalog

print(json.dumps(tool_catalog(), indent=2))
"""

    checklist_md = """\
## Stage 3 checklist

- [ ] All 26 self-tests pass (fee + date)
- [ ] Every fee value matches a corpus document
      (`PASS-001`, `CNIC-001`, `CNIC-007`, `DL-001`, `DL-003`, `DL-006`, `DL-007`)
- [ ] `processing_date_calculator` correctly skips weekends and holidays
- [ ] `tool_catalog()` describes both tools for Stage 5

## Handoff to Stage 4

Stage 4 builds the **baseline RAG pipeline** (`V1` when extended later):

1. `retrieve(query, k=5)` from `src.retrieval` (from Stage 2)
2. Build a numbered context `[1] ... [2] ... [3] ...` from the chunks
3. Call the Groq LLM with `ANSWER_PROMPT` from `config.prompts`
4. Return `{answer, citations, sources}` where `sources` lists
   `doc_id, title, source_url` for each cited chunk.

Stage 5 then wraps this inside LangGraph with a router, a retrieval agent,
a tool agent (using the two Stage 3 tools), an answer node, and a verifier
that can send the question back for another search if unsupported.
"""

    cells = [
        _md_cell("s3-intro", intro_md),
        _code_cell("s3-root", root_cell),
        _md_cell("s3-fee-md", fee_demo_md),
        _code_cell("s3-fee", fee_demo),
        _md_cell("s3-list-md", price_list_md),
        _code_cell("s3-list", price_list),
        _md_cell("s3-date-md", date_demo_md),
        _code_cell("s3-date", date_demo),
        _md_cell("s3-tests-md", tests_md),
        _code_cell("s3-tests", tests),
        _md_cell("s3-schema-md", schema_md),
        _code_cell("s3-schema", schema),
        _md_cell("s3-checklist", checklist_md),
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
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return NOTEBOOK_PATH


# ===========================================================================
#  Entry point
# ===========================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Stage 3 — Tools: fee calculator and processing-date calculator")
    print("=" * 70)
    summary = run_all_tests()
    nb_path = write_notebook()
    print(f"\nNotebook written: {nb_path}")
    print("Stage 3 complete. Open notebooks/Stage3_Tools.ipynb")
    if summary["failed"] > 0:
        raise SystemExit(1)