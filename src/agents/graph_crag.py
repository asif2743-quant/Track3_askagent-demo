"""Build the AskAgent CRAG graph (Stage 6 / V3)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import END, START, StateGraph

from config.settings import MAX_RETRIES
from src.agents.nodes import (
    after_router,
    after_tool,
    after_verifier,
    answer_node,
    out_of_scope_node,
    prepare_retry_node,
    retrieval_node,
    router_node,
    tool_node,
    verifier_node,
)
from src.agents.nodes_crag import (
    after_crag_grader,
    crag_corrective_retrieval_node,
    crag_grader_node,
)
from src.agents.state import AgentState


def build_crag_graph():
    g = StateGraph(AgentState)

    g.add_node("router", router_node)
    g.add_node("retrieval", retrieval_node)
    g.add_node("tool", tool_node)
    g.add_node("answer", answer_node)
    g.add_node("verifier", verifier_node)
    g.add_node("prepare_retry", prepare_retry_node)
    g.add_node("out_of_scope", out_of_scope_node)

    g.add_node("crag_grader", crag_grader_node)
    g.add_node("crag_corrective", crag_corrective_retrieval_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        after_router,
        {
            "retrieval": "retrieval",
            "tool": "tool",
            "both": "tool",
            "out_of_scope": "out_of_scope",
        },
    )
    g.add_conditional_edges("tool", after_tool,
                            {"retrieval": "retrieval", "answer": "answer"})

    g.add_edge("retrieval", "crag_grader")
    g.add_conditional_edges(
        "crag_grader",
        after_crag_grader,
        {"corrective": "crag_corrective", "answer": "answer"},
    )
    g.add_edge("crag_corrective", "crag_grader")

    g.add_edge("answer", "verifier")
    g.add_conditional_edges(
        "verifier",
        after_verifier,
        {"end": END, "retry": "prepare_retry"},
    )
    g.add_edge("prepare_retry", "retrieval")
    g.add_edge("out_of_scope", END)

    return g.compile()


def run_crag_agent(question: str, max_retries: int = MAX_RETRIES) -> dict:
    graph = build_crag_graph()
    return graph.invoke({
        "question": question,
        "retries": 0,
        "max_retries": max_retries,
        "crag_corrections": 0,
        "trace": [],
    })