"""Deterministic metrics for Stage 8 evaluation."""
from __future__ import annotations

import re
from typing import Any

_UNICODE_FOLD = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2015": "-", "\u2212": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",
})


def normalize(text: Any) -> str:
    text = (text or "").translate(_UNICODE_FOLD).lower().replace(",", "")
    return re.sub(r"\s+", " ", str(text)).strip()


def recall_at_k(retrieved_doc_ids: list[str],
                expected_doc_ids: list[str]) -> int | None:
    """1 if any expected doc in retrieved, 0 otherwise, None if N/A."""
    if not expected_doc_ids:
        return None
    if not retrieved_doc_ids:
        return 0
    expected = set(expected_doc_ids)
    return 1 if any(d in expected for d in retrieved_doc_ids) else 0


def exact_match_tool(answer: str, expected_value: Any,
                     expected_keywords: list[str] | None = None) -> bool | None:
    """True if answer contains the expected value or any keyword."""
    if expected_value is None:
        return None
    ans = normalize(answer)
    if normalize(str(expected_value)) in ans:
        return True
    for kw in (expected_keywords or []):
        if normalize(kw) in ans:
            return True
    return False


def refusal_correct(is_refusal: bool) -> bool:
    return bool(is_refusal)


def _mean(values: list) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return round(sum(vals) / len(vals), 3) if vals else None


def _frac(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(sum(1 for v in vals if v) / len(vals), 3)


def aggregate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "recall_at_k": _frac([r.get("recall_at_k") for r in rows]),
        "correctness_avg": _mean([r.get("correctness_score") for r in rows]),
        "faithfulness_avg": _mean([r.get("faithfulness_score") for r in rows]),
        "tool_em_rate": _frac([r.get("tool_exact_match") for r in rows]),
        "refusal_acc": _frac([r.get("refusal_ok") for r in rows]),
    }