"""
Targeted re-run: remove the 4 rate-limited tool questions from v2_stage5
in the checkpoint, so the next `python scripts/stage8_evaluate.py --system
v2_stage5` re-runs ONLY those 4 (not all 30).

No API calls are made here — this just edits the checkpoint file.

Usage:
    python scripts/rerun_v2_tool_questions.py
    python scripts/stage8_evaluate.py --system v2_stage5
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "outputs" / "results" / "stage8_checkpoint.json"

FAILED_QIDS = {"Q023", "Q024", "Q025", "Q026"}

if not CKPT.exists():
    print(f"Missing checkpoint: {CKPT}")
    sys.exit(1)

data = json.loads(CKPT.read_text(encoding="utf-8"))

if "v2_stage5" not in data:
    print("No v2_stage5 key in checkpoint. Run Stage 8 V2 first.")
    sys.exit(1)

before = len(data["v2_stage5"])
removed = [r for r in data["v2_stage5"] if r["qid"] in FAILED_QIDS]
data["v2_stage5"] = [r for r in data["v2_stage5"] if r["qid"] not in FAILED_QIDS]
after = len(data["v2_stage5"])

print(f"v2_stage5: {before} → {after} records")
print(f"Removed ({len(removed)}):")
for r in removed:
    print(f"  {r['qid']}  answer={r['answer'][:60]!r}")

CKPT.write_text(json.dumps(data, indent=2), encoding="utf-8")
print(f"\nCheckpoint updated: {CKPT}")
print("Now run:  python scripts/stage8_evaluate.py --system v2_stage5")
print("This will re-run ONLY Q023, Q024, Q025, Q026 (4 questions, ~3 min).")