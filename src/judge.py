"""LLM-based judges for Stage 8 evaluation."""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.prompts import (
    JUDGE_CORRECTNESS_PROMPT,
    JUDGE_FAITHFULNESS_PROMPT,
)
from src.llm import get_llm


def _extract_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def _format_sources(sources: list[dict]) -> str:
    lines: list[str] = []
    for s in sources:
        rank = s.get("rank", "?")
        title = s.get("title", "")
        text = (s.get("text") or "")[:600]
        lines.append(f"[{rank}] {title}\n{text}")
    return "\n\n".join(lines)


def judge_correctness(question: str, reference: str, answer: str,
                      max_attempts: int = 2) -> dict:
    """Score 1-5. Returns {'score': int|None, 'reason': str}."""
    if not answer or not answer.strip():
        return {"score": 1, "reason": "empty answer"}
    last_reason = "unknown"
    for attempt in range(max_attempts):
        try:
            llm = get_llm(max_tokens=200)
            prompt = JUDGE_CORRECTNESS_PROMPT.substitute(
                question=question, reference=reference, answer=answer
            )
            resp = llm.invoke(prompt)
            data = _extract_json(resp.content) or {}
            score = data.get("score")
            if isinstance(score, int) and 1 <= score <= 5:
                return {"score": score, "reason": str(data.get("reason", ""))[:200]}
            last_reason = "unparseable"
        except Exception as exc:
            last_reason = f"error: {exc}"
        if attempt < max_attempts - 1:
            time.sleep(15)
    return {"score": None, "reason": last_reason}


def judge_faithfulness(question: str, sources: list[dict], answer: str,
                       max_attempts: int = 2) -> dict:
    """Score 1-5. Returns {'score': int|None, 'reason': str, 'unsupported_claims': list}."""
    if not sources:
        return {"score": None, "reason": "no sources", "unsupported_claims": []}
    if not answer or not answer.strip():
        return {"score": 1, "reason": "empty answer", "unsupported_claims": []}
    last_reason = "unknown"
    for attempt in range(max_attempts):
        try:
            llm = get_llm(max_tokens=250)
            prompt = JUDGE_FAITHFULNESS_PROMPT.substitute(
                question=question,
                sources=_format_sources(sources),
                answer=answer,
            )
            resp = llm.invoke(prompt)
            data = _extract_json(resp.content) or {}
            score = data.get("score")
            if isinstance(score, int) and 1 <= score <= 5:
                return {
                    "score": score,
                    "reason": str(data.get("reason", ""))[:200],
                    "unsupported_claims": list(data.get("unsupported_claims") or []),
                }
            last_reason = "unparseable"
        except Exception as exc:
            last_reason = f"error: {exc}"
        if attempt < max_attempts - 1:
            time.sleep(15)
    return {"score": None, "reason": last_reason, "unsupported_claims": []}