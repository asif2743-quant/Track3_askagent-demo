"""
Stage 9 — Plots and report assets.

Reads outputs/results/stage8_evaluation.json and produces:
  - 7 PNG + PDF figures in outputs/plots/
  - 1 markdown file report/report_data.md with all tables pre-formatted
  - notebooks/Stage9_Plots_and_Report_Assets.ipynb

Zero API calls. Deterministic. Safe to re-run anytime.

Usage:
  python scripts/stage9_plots.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import RESULTS_DIR
from src.plots import generate_all_plots

NOTEBOOK_PATH = ROOT / "notebooks" / "Stage9_Plots_and_Report_Assets.ipynb"
RESULTS_PATH = RESULTS_DIR / "stage8_evaluation.json"
STAGE9_JSON = RESULTS_DIR / "stage9_plots.json"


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
# Stage 9 — Plots and Report Assets

Generates all figures and tables needed for the final report from
`outputs/results/stage8_evaluation.json`.

**No LLM calls. Deterministic. Safe to re-run anytime.**

Produces:
- 7 plots (PNG + PDF) in `outputs/plots/`
- `report/report_data.md` with 5 pre-formatted markdown tables
"""

    root = """\
from pathlib import Path
import os, sys
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    generate_md = "## 1. Generate everything in one call"
    generate = """\
from src.plots import generate_all_plots
from IPython.display import Image, display

outputs = generate_all_plots()

print('\\nGenerated files:')
for key, val in outputs.items():
    if isinstance(val, dict) and 'png' in val:
        print(f'  {key}: {Path(val["png"]).name}')
    elif isinstance(val, str):
        print(f'  {key}: {val}')
"""

    ablation_md = "## 2. Ablation metrics bar chart"
    ablation = """\
display(Image(filename=outputs['01_ablation_metrics']['png']))
"""

    category_md = "## 3. Correctness by category"
    category = """\
display(Image(filename=outputs['02_correctness_by_category']['png']))
"""

    type_md = "## 4. Correctness by question type"
    qtype = """\
display(Image(filename=outputs['03_correctness_by_question_type']['png']))
"""

    faith_md = "## 5. Faithfulness distribution (V2 vs V3)"
    faith = """\
display(Image(filename=outputs['04_faithfulness_distribution']['png']))
"""

    recall_md = "## 6. Recall@k per question"
    recall = """\
display(Image(filename=outputs['05_recall_heatmap']['png']))
"""

    fail_md = "## 7. Correctness per question (heatmap)"
    fail = """\
display(Image(filename=outputs['06_failure_heatmap']['png']))
"""

    tool_md = "## 8. Tool exact-match and refusal accuracy"
    tool = """\
display(Image(filename=outputs['07_tool_and_refusal']['png']))
"""

    report_md = "## 9. Pre-formatted report tables"
    report = """\
from IPython.display import Markdown

md_path = Path(outputs['report_markdown'])
Markdown(md_path.read_text(encoding='utf-8'))
"""

    files_md = "## 10. Files produced"
    files = """\
print('Plots in outputs/plots/:')
for p in sorted(Path('outputs/plots').glob('*')):
    print(f'  {p.name}')
print()
print('Report:')
print(f'  {outputs["report_markdown"]}')
"""

    checklist_md = """\
## Stage 9 checklist

- [ ] 7 PNG files in `outputs/plots/`
- [ ] 7 PDF files in `outputs/plots/` (for LaTeX)
- [ ] `report/report_data.md` contains 5 markdown tables
- [ ] All figures visually distinct and readable
- [ ] Headline (V3 faithfulness > V2 faithfulness) visible in plot 04

## Final handoff

Copy-paste `report/report_data.md` into your paper's Results section.
Embed `outputs/plots/*.png` as figures. Everything is deterministic —
re-running regenerates identical output.

**Project complete:**
- Stage 0–2: corpus + FAISS index (36 docs, 108 chunks)
- Stage 3: fee and date tools
- Stage 4: baseline RAG
- Stage 5: LangGraph agent (6/6 routes)
- Stage 6: CRAG (9/9, 1 corrective fire)
- Stage 7: 30-question test set
- Stage 8: 3-way ablation (V1 vs V2 vs V3, 90 runs)
- Stage 9: figures and report assets
"""

    cells = [
        _md("s9-intro", intro),
        _code("s9-root", root),
        _md("s9-generate-md", generate_md),
        _code("s9-generate", generate),
        _md("s9-ablation-md", ablation_md),
        _code("s9-ablation", ablation),
        _md("s9-category-md", category_md),
        _code("s9-category", category),
        _md("s9-type-md", type_md),
        _code("s9-type", qtype),
        _md("s9-faith-md", faith_md),
        _code("s9-faith", faith),
        _md("s9-recall-md", recall_md),
        _code("s9-recall", recall),
        _md("s9-fail-md", fail_md),
        _code("s9-fail", fail),
        _md("s9-tool-md", tool_md),
        _code("s9-tool", tool),
        _md("s9-report-md", report_md),
        _code("s9-report", report),
        _md("s9-files-md", files_md),
        _code("s9-files", files),
        _md("s9-checklist", checklist_md),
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
def run_all() -> dict:
    print("=" * 70)
    print("Stage 9 — Plots and Report Assets")
    print("=" * 70)

    if not RESULTS_PATH.exists():
        print(f"ERROR: missing {RESULTS_PATH}. Run Stage 8 first.")
        sys.exit(1)

    outputs = generate_all_plots(RESULTS_PATH)

    # Save a manifest
    STAGE9_JSON.parent.mkdir(parents=True, exist_ok=True)
    STAGE9_JSON.write_text(
        json.dumps({
            "stage": 9,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(RESULTS_PATH),
            "outputs": outputs,
        }, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Plots dir      : {ROOT / 'outputs' / 'plots'}")
    print(f"Report         : {outputs['report_markdown']}")
    print(f"Manifest       : {STAGE9_JSON}")
    print("=" * 70)
    return outputs


if __name__ == "__main__":
    run_all()
    nb = write_notebook()
    print(f"Notebook written: {nb}")
    print("Stage 9 complete. Open notebooks/Stage9_Plots_and_Report_Assets.ipynb")