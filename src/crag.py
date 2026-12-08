"""
Corrective RAG (CRAG) extension for AskAgent (Stage 6).

Grades each retrieved chunk for relevance with CRAG_GRADER_PROMPT, computes
the maximum score, and signals whether a corrective re-query should fire.
"""
from __future__ import annotations

import json
import time
import re
from dataclasses import dataclass

from config.prompts import CRAG_GRADER_PROMPT
from config.settings import CRAG_THRESHOLD
from src.llm import get_fast_llm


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


@dataclass
class ChunkGrade:
    chunk_id: str
    doc_id: str
    score: float
    relevant: bool
    reason: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "score": self.score,
            "relevant": self.relevant,
            "reason": self.reason,
        }


def grade_chunk(question: str, chunk: dict) -> ChunkGrade:
    chunk_id = chunk.get("chunk_id", "?")
    doc_id = chunk.get("doc_id", "?")
    text = chunk.get("text", "")
    try:
        llm = get_fast_llm(max_tokens=250)
        prompt = CRAG_GRADER_PROMPT.substitute(question=question, chunk=text)
        resp = llm.invoke(prompt)
        data = _extract_json(resp.content) or {}
        score = max(0.0, min(1.0, float(data.get("score", 0.0) or 0.0)))
        return ChunkGrade(
            chunk_id=chunk_id,
            doc_id=doc_id,
            score=score,
            relevant=bool(data.get("relevant", score >= 0.5)),
            reason=str(data.get("reason", ""))[:200],
        )
    except Exception as exc:
        return ChunkGrade(chunk_id=chunk_id, doc_id=doc_id, score=0.0,
                          relevant=False, reason=f"grader failed: {exc}")


def grade_chunks(question: str, chunks: list[dict]) -> list[ChunkGrade]:
    """Grade every retrieved chunk sequentially, with a small gap between
    calls so a 5-chunk grade does not trip Groq's per-minute rate limit."""
    grades: list[ChunkGrade] = []
    for i, c in enumerate(chunks):
        grades.append(grade_chunk(question, c))
        if i < len(chunks) - 1:
            time.sleep(0.25)
    return grades


def best_score(grades: list[ChunkGrade]) -> float:
    return max((g.score for g in grades), default=0.0)


def avg_score(grades: list[ChunkGrade]) -> float:
    return sum(g.score for g in grades) / len(grades) if grades else 0.0


def should_corrective(grades: list[ChunkGrade],
                      threshold: float = CRAG_THRESHOLD) -> bool:
    return best_score(grades) < threshold


def build_corrective_query(question: str) -> str:
    try:
        llm = get_fast_llm(max_tokens=200)
        prompt = (
            "The previous retrieval for this question returned low-relevance "
            "results. Rewrite the question as a more specific search query that "
            "will surface official rules, exact figures, or step-by-step "
            "instructions on Pakistani citizen services. Keep all entity names, "
            "numbers, and dates from the original question.\n\n"
            f"Question: {question}\n\n"
            "Return ONLY the query text, no explanation."
        )
        resp = llm.invoke(prompt)
        out = (resp.content or "").strip()
        return out or question
    except Exception:
        return question