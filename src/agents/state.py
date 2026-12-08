"""Shared state schema for the AskAgent LangGraph."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # Input
    question: str

    # Routing
    route: str                       # "retrieval" | "tool" | "both" | "out_of_scope"
    route_reason: str
    tool_name: str | None

    # Retrieval
    search_query: str
    retrieved_chunks: list[dict]

    # Tool
    tool_args: dict
    tool_result: dict | None

    # Answer
    context: str
    sources: list[dict]
    answer: str
    is_refusal: bool
    cited_sources: list[dict]
    cited_ranks: list[int]

    # Verification
    verification: dict
    retries: int
    max_retries: int

    # CRAG extension (Stage 6)
    crag_grades: list[dict]
    crag_best_score: float
    crag_action: str                 # "accept" | "corrective"
    crag_corrections: int

    # Meta
    trace: list[dict[str, Any]]
    error: str | None
    duration_s: float