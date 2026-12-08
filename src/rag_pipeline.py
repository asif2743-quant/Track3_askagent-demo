"""
Baseline RAG pipeline for AskAgent.

retrieve() from Stage 2 -> numbered context [1] [2] ... -> Groq LLM ->
answer with citations -> explicit refusal when context is insufficient.

Public API:
    rag_answer(query, k=5, use_rewrite=False) -> dict
    rewrite_query(question) -> str     (used by Stage 5's retrieval agent)
    is_refusal(answer) -> bool
    parse_citations(answer, sources) -> list[dict]
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.prompts import ANSWER_PROMPT, QUERY_REWRITE_PROMPT
from config.settings import TOP_K
from src.llm import get_fast_llm, get_llm
from src.retrieval import retrieve

REFUSAL_SENTENCE = "I don't know based on the provided documents."


# ---------------------------------------------------------------------------
#  Content helpers
# ---------------------------------------------------------------------------
_BRACKET_NORMALIZE_RE = re.compile(
    r"【(\d+)(?:†[^】]*)?】"     # 【1】 and 【1†L9-L11】  ->  [1]
)


def _clean_content(text: str) -> str:
    """Strip reasoning tags, normalise GPT-OSS bracket citations to the
    brief's required [N] style, and remove stray answer prefixes."""
    if not text:
        return ""
    text = text.strip()
    for tag in ("reasoning", "thinking"):
        text = re.sub(
            rf"<{tag}>.*?</{tag}>",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    # Convert GPT-OSS '【N】' / '【N†L9-L11】' to the required '[N]' style.
    text = _BRACKET_NORMALIZE_RE.sub(r"[\1]", text)
    for prefix in ("Answer:", "ANSWER:", "Final answer:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip()


# ---------------------------------------------------------------------------
#  Context building
# ---------------------------------------------------------------------------
def build_context(chunks: list[dict]) -> tuple[str, list[dict]]:
    """Build numbered context and parallel source list.

    Returns (context_string, sources) where sources[i] corresponds to [i+1].
    """
    lines: list[str] = []
    sources: list[dict] = []
    for rank, chunk in enumerate(chunks, start=1):
        lines.append(
            f"[{rank}] {chunk['title']} ({chunk['doc_id']}, "
            f"published {chunk['published_date']})\n"
            f"{chunk['text']}"
        )
        sources.append(
            {
                "rank": rank,
                "doc_id": chunk["doc_id"],
                "title": chunk["title"],
                "category": chunk["category"],
                "source_url": chunk["source_url"],
                "published_date": chunk["published_date"],
                "chunk_id": chunk["chunk_id"],
                "score": float(chunk["score"]),
            }
        )
    return "\n\n".join(lines), sources


# ---------------------------------------------------------------------------
#  Citation parsing
# ---------------------------------------------------------------------------
_CITE_RE = re.compile(
    r"\[(\d+)\]"                        # [1], [2]  (the brief's required style)
    r"|【(\d+)(?:†[^】]*)?】"           # 【1】 and 【1†L9-L11】 (GPT-OSS fallback style)
)


def parse_citations(answer: str, sources: list[dict]) -> list[dict]:
    """Return the sources whose ranks appear in the answer.

    Accepts both the brief's required [N] style and GPT-OSS's
    【N】 / 【N†Lx-Ly】 fallback style.
    """
    ranks: set[int] = set()
    for match in _CITE_RE.finditer(answer or ""):
        rank_str = match.group(1) or match.group(2)
        if rank_str:
            ranks.add(int(rank_str))
    return [sources[r - 1] for r in sorted(ranks) if 1 <= r <= len(sources)]


# ---------------------------------------------------------------------------
#  Refusal detection
# ---------------------------------------------------------------------------
_REFUSAL_PREFIXES = (
    "i don't know",
    "i do not know",
    "unable to answer",
    "cannot answer",
    "can't answer",
)
_REFUSAL_PHRASES = (
    "not contain",
    "not provided",
    "no information",
    "insufficient information",
    "does not specify",
    "do not specify",
)


def is_refusal(answer: str) -> bool:
    """True when the answer is an explicit refusal."""
    a = (answer or "").lower().strip()
    if not a:
        return True
    if REFUSAL_SENTENCE.lower() in a:
        return True
    if a.startswith(_REFUSAL_PREFIXES):
        return True
    if len(a.split()) < 30 and any(p in a for p in _REFUSAL_PHRASES):
        return True
    return False


# ---------------------------------------------------------------------------
#  Query rewrite (used by Stage 5)
# ---------------------------------------------------------------------------
def rewrite_query(question: str) -> str:
    """Rewrite the user question into a short search query."""
    if not question or not question.strip():
        return ""
    prompt = QUERY_REWRITE_PROMPT.substitute(question=question)
    llm = get_fast_llm(max_tokens=200)
    response = llm.invoke(prompt)
    return _clean_content(response.content)


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------
def rag_answer(
    query: str,
    k: int = TOP_K,
    use_rewrite: bool = False,
) -> dict:
    """Run retrieval + generation and return a structured result.

    Return dict keys:
      ok, query, search_query, answer, is_refusal,
      num_chunks, k, sources, cited_sources, cited_ranks,
      error, duration_s
    """
    started = time.time()
    query = (query or "").strip()
    if not query:
        return _error_result(query, "empty query", started)

    # Step 1 — retrieval (with optional rewrite)
    search_query = query
    if use_rewrite:
        try:
            search_query = rewrite_query(query) or query
        except Exception as exc:
            search_query = query
            # continue with the original query; log via error field below

    try:
        chunks = retrieve(search_query, k=k)
    except FileNotFoundError as exc:
        return _error_result(query, f"index not built: {exc}", started, search_query)
    except Exception as exc:
        return _error_result(query, f"retrieval failed: {exc}", started, search_query)

    if not chunks:
        return _refusal_result(query, search_query, [], k, started)

    # Step 2 — build numbered context
    context, sources = build_context(chunks)

    # Step 3 — call the LLM
    prompt = ANSWER_PROMPT.substitute(context=context, question=query)
    try:
        llm = get_llm()
        response = llm.invoke(prompt)
        answer = _clean_content(response.content)
    except Exception as exc:
        return _error_result(query, f"LLM call failed: {exc}", started, search_query, sources)

    if not answer:
        answer = REFUSAL_SENTENCE

    # Step 4 — parse citations and detect refusal
    cited_sources = parse_citations(answer, sources)
    refusal = is_refusal(answer)

    return {
        "ok": True,
        "query": query,
        "search_query": search_query,
        "answer": answer,
        "is_refusal": refusal,
        "num_chunks": len(chunks),
        "k": k,
        "sources": sources,
        "cited_sources": cited_sources,
        "cited_ranks": [s["rank"] for s in cited_sources],
        "error": None,
        "duration_s": round(time.time() - started, 2),
    }


def _error_result(query, error, started, search_query=None, sources=None) -> dict:
    return {
        "ok": False,
        "query": query,
        "search_query": search_query or query,
        "answer": REFUSAL_SENTENCE,
        "is_refusal": True,
        "num_chunks": 0,
        "k": TOP_K,
        "sources": sources or [],
        "cited_sources": [],
        "cited_ranks": [],
        "error": error,
        "duration_s": round(time.time() - started, 2),
    }


def _refusal_result(query, search_query, sources, k, started) -> dict:
    return {
        "ok": True,
        "query": query,
        "search_query": search_query,
        "answer": REFUSAL_SENTENCE,
        "is_refusal": True,
        "num_chunks": 0,
        "k": k,
        "sources": sources,
        "cited_sources": [],
        "cited_ranks": [],
        "error": None,
        "duration_s": round(time.time() - started, 2),
    }