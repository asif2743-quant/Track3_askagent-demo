"""CRAG-specific nodes for the AskAgent LangGraph (Stage 6 extension)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import CRAG_MAX_CORRECTIONS, CRAG_THRESHOLD, CRAG_TOP_K
from src.agents.nodes import _build_doc_sources
from src.agents.state import AgentState
from src.crag import (
    avg_score,
    best_score,
    build_corrective_query,
    grade_chunks,
    should_corrective,
)
from src.retrieval import retrieve


def crag_grader_node(state: AgentState) -> dict:
    question = state["question"]
    chunks = state.get("retrieved_chunks", [])
    corrections_used = int(state.get("crag_corrections", 0))
    t0 = time.time()

    grades = grade_chunks(question, chunks)
    bs = best_score(grades)
    avs = avg_score(grades)

    if not chunks:
        action = "accept"
    elif should_corrective(grades, CRAG_THRESHOLD) and corrections_used < CRAG_MAX_CORRECTIONS:
        action = "corrective"
    else:
        action = "accept"

    trace = list(state.get("trace", []))
    trace.append({
        "node": "crag_grader",
        "num_chunks": len(chunks),
        "best_score": round(bs, 3),
        "avg_score": round(avs, 3),
        "threshold": CRAG_THRESHOLD,
        "action": action,
        "corrections_used": corrections_used,
        "duration_s": round(time.time() - t0, 2),
    })
    return {
        "crag_grades": [g.to_dict() for g in grades],
        "crag_best_score": bs,
        "crag_action": action,
        "trace": trace,
    }


def crag_corrective_retrieval_node(state: AgentState) -> dict:
    question = state["question"]
    t0 = time.time()
    new_query = build_corrective_query(question)
    try:
        chunks = retrieve(new_query, k=CRAG_TOP_K)
        error = None
    except Exception as exc:
        chunks = []
        error = f"corrective retrieval failed: {exc}"

    sources = _build_doc_sources(chunks)
    trace = list(state.get("trace", []))
    trace.append({
        "node": "crag_corrective",
        "corrective_query": new_query,
        "k": CRAG_TOP_K,
        "num_chunks": len(chunks),
        "top_doc_ids": [s["doc_id"] for s in sources[:3]],
        "error": error,
        "duration_s": round(time.time() - t0, 2),
    })
    return {
        "search_query": new_query,
        "retrieved_chunks": chunks,
        "sources": sources,
        "crag_corrections": int(state.get("crag_corrections", 0)) + 1,
        "error": error,
        "trace": trace,
    }


def after_crag_grader(state: AgentState) -> str:
    return "corrective" if state.get("crag_action") == "corrective" else "answer"