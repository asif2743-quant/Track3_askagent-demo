"""LangGraph node implementations for AskAgent."""
from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.prompts import (
    ANSWER_PROMPT,
    ROUTER_PROMPT,
    TOOL_EXTRACT_PROMPT,
    VERIFIER_PROMPT,
)
from config.settings import MAX_RETRIES, TOP_K
from src.agents.state import AgentState
from src.llm import get_fast_llm, get_llm
from src.rag_pipeline import (
    REFUSAL_SENTENCE,
    _clean_content,
    is_refusal,
    parse_citations,
    rewrite_query,
)
from src.retrieval import retrieve
from src.tools import fee_calculator, processing_date_calculator

OUT_OF_SCOPE_ANSWER = (
    "This question is outside my scope. I can help with Pakistani citizen "
    "services: passports, CNIC/NADRA, driving licences, and FBR tax filing. "
    "Please ask about one of those topics."
)


# ===========================================================================
#  JSON parsing helper
# ===========================================================================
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


# ===========================================================================
#  Heuristic fallbacks (used when the LLM returns invalid JSON)
# ===========================================================================
_OUT_OF_SCOPE_WORDS = (
    "weather", "prime minister", "president", "cricket", "sports",
    "news", "movie", "song", "recipe", "entertain", "translate", "poem",
)
_TOOL_WORDS = (
    "how much", "fee", "cost", "total", "calculate", "how many days",
    "when will", "processing time", "ready by", "apply today", "apply on",
)
_RETR_WORDS = (
    "what documents", "documents required", "how to", "process", "steps",
    "what is the deadline", "deadline", "which", "where", "requirement",
    "required", "renew",
)
_DATE_HINTS = ("when", "date", "ready by", "processing time", "how many days")


def _heuristic_route(question: str) -> tuple[str, str | None]:
    q = question.lower()
    if any(w in q for w in _OUT_OF_SCOPE_WORDS):
        return "out_of_scope", None
    has_tool = any(w in q for w in _TOOL_WORDS)
    has_retr = any(w in q for w in _RETR_WORDS)
    tool_name = (
        "processing_date_calculator"
        if any(h in q for h in _DATE_HINTS)
        else "fee_calculator"
    )
    if has_tool and has_retr:
        return "both", tool_name
    if has_tool:
        return "tool", tool_name
    return "retrieval", None


# ===========================================================================
#  Router node
# ===========================================================================
def _deterministic_router_override(question: str) -> tuple[str, str | None] | None:
    """Return (route, tool_name) when the question pattern-matches a route
    that the LLM has proven flaky on. Returns None otherwise (LLM decides).

    Currently handles:
      - IDP / International Driving Permit fee questions — LLM misclassifies
        as 'retrieval' but they require arithmetic the tool provides.
      - Explicit start-date + 'when will' processing-date questions.
    """
    q = question.lower()
    if ("idp" in q or "international driving permit" in q) and \
       any(w in q for w in ("fee", "cost", "total", "how much", "charge")):
        return ("tool", "fee_calculator")
    if re.search(r"\b\d{4}-\d{2}-\d{2}\b", q) and \
       any(w in q for w in ("when will", "ready on", "ready by", "how many days",
                             "when would", "completion")):
        return ("tool", "processing_date_calculator")
    return None


def router_node(state: AgentState) -> dict:
    question = state["question"]
    t0 = time.time()
    route: str | None = None
    tool_name: str | None = None
    reason = ""

    # Deterministic override (bypasses LLM for known-flaky patterns)
    override = _deterministic_router_override(question)
    if override is not None:
        route, tool_name = override
        reason = "deterministic override"
    else:
        try:
            llm = get_fast_llm(max_tokens=200)
            prompt = ROUTER_PROMPT.substitute(question=question)
            resp = llm.invoke(prompt)
            data = _extract_json(_clean_content(resp.content))
            if data and data.get("route") in {"retrieval", "tool", "both", "out_of_scope"}:
                route = data["route"]
                tool_name = data.get("tool_name")
                reason = str(data.get("reason", ""))[:200]
        except Exception as exc:
            reason = f"router LLM failed: {exc}"

    if route is None:
        route, tool_name = _heuristic_route(question)
        reason = reason or "fallback heuristic"

    trace = list(state.get("trace", []))
    trace.append({
        "node": "router",
        "route": route,
        "tool_name": tool_name,
        "reason": reason,
        "override": override is not None,
        "duration_s": round(time.time() - t0, 2),
    })
    return {"route": route, "tool_name": tool_name, "route_reason": reason, "trace": trace}


# ===========================================================================
#  Retrieval node (also used for retries + tool-fallback)
# ===========================================================================
def _build_doc_sources(chunks: list[dict]) -> list[dict]:
    sources: list[dict] = []
    for rank, chunk in enumerate(chunks, start=1):
        sources.append({
            "rank": rank,
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "category": chunk["category"],
            "source_url": chunk["source_url"],
            "published_date": chunk["published_date"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": float(chunk["score"]),
            "type": "document",
        })
    return sources


def _build_retry_query(question: str, attempt: int) -> str:
    """On retry, nudge the rewrite toward more specific terms."""
    hint = "find precise details, numbers, or conditions about"
    if attempt >= 2:
        hint = "find authoritative or official sources about"
    try:
        llm = get_fast_llm(max_tokens=200)
        prompt = (
            f"Rewrite this question as a search query that will {hint}: "
            f"{question}\nReturn ONLY the query text, no explanation."
        )
        resp = llm.invoke(prompt)
        out = _clean_content(resp.content).strip()
        return out or question
    except Exception:
        return question


def retrieval_node(state: AgentState) -> dict:
    question = state["question"]
    retries = int(state.get("retries", 0))
    t0 = time.time()

    if retries == 0:
        try:
            search_query = rewrite_query(question) or question
        except Exception:
            search_query = question
    else:
        search_query = _build_retry_query(question, retries)

    k = TOP_K + 2 * retries
    try:
        chunks = retrieve(search_query, k=k)
        error = None
    except Exception as exc:
        chunks = []
        error = f"retrieval failed: {exc}"

    sources = _build_doc_sources(chunks)
    trace = list(state.get("trace", []))
    trace.append({
        "node": "retrieval",
        "search_query": search_query,
        "k": k,
        "num_chunks": len(chunks),
        "top_doc_ids": [s["doc_id"] for s in sources[:3]],
        "retry": retries,
        "tool_fallback": (
            state.get("route") == "tool"
            and (state.get("tool_result") or {}).get("ok") is False
        ),
        "error": error,
        "duration_s": round(time.time() - t0, 2),
    })
    return {
        "search_query": search_query,
        "retrieved_chunks": chunks,
        "sources": sources,
        "error": error,
        "trace": trace,
    }


# ===========================================================================
#  Tool node
# ===========================================================================
_TOOL_ARG_FIELDS = (
    "service", "pages", "validity_years", "processing",
    "card_type", "service_type", "speed", "zone", "province",
    "vehicle", "licence_type",
    "start_date", "working_days", "processing_mode",
    "include_weekends", "subtype",
)


def _safe_call_tool(tool_fn, args: dict, max_removals: int = 5) -> dict:
    """Call tool_fn(**args), iteratively stripping any kwarg the tool rejects.

    If the tool raises TypeError('unexpected keyword argument X'), remove X
    and retry, up to max_removals times. Any other exception is surfaced
    verbatim so the caller sees the tool's real error message.
    """
    if not args:
        try:
            return tool_fn()
        except Exception as exc:
            return {
                "ok": False,
                "tool": getattr(tool_fn, "__name__", "tool"),
                "error": f"{type(exc).__name__}: {exc}",
            }

    current = dict(args)
    for _ in range(max_removals):
        try:
            return tool_fn(**current) if current else tool_fn()
        except TypeError as exc:
            m = re.search(r"unexpected keyword argument ['\"](\w+)['\"]", str(exc))
            if not m or m.group(1) not in current:
                return {
                    "ok": False,
                    "tool": getattr(tool_fn, "__name__", "tool"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            current.pop(m.group(1))
        except Exception as exc:
            return {
                "ok": False,
                "tool": getattr(tool_fn, "__name__", "tool"),
                "error": f"{type(exc).__name__}: {exc}",
            }
    return {
        "ok": False,
        "tool": getattr(tool_fn, "__name__", "tool"),
        "error": "too many unexpected keyword arguments",
    }

def _extract_tool_args(question: str, tool_name: str) -> dict:
    """Ask the LLM to extract tool arguments, then apply robust heuristics
    so the tool is always called with complete args even if the fast LLM
    fails (rate limit, timeout, empty response)."""
    try:
        llm = get_fast_llm(max_tokens=400)
        prompt = TOOL_EXTRACT_PROMPT.substitute(question=question)
        resp = llm.invoke(prompt)
        data = _extract_json(_clean_content(resp.content)) or {}
    except Exception:
        data = {}

    args = {k: data[k] for k in _TOOL_ARG_FIELDS if k in data and data[k] is not None}
    args.pop("tool", None)

    q = question.lower()

    if tool_name == "fee_calculator":
        # --- IDP OVERRIDE (must run before service inference) ---
        q_has_idp = ("idp" in q) or ("international driving permit" in q)
        if q_has_idp:
            args["service"] = "idp"
            args.pop("province", None)
            args.pop("licence_type", None)

        # --- Service inference ---
        if "service" not in args:
            if "passport" in q:
                args["service"] = "passport"
            elif "nicop" in q:
                args["service"] = "nicop"
            elif "cnic" in q or "nadra" in q:
                args["service"] = "cnic"
            elif "licence" in q or "license" in q:
                args["service"] = "driving_license"

        # --- Province inference (skip for IDP) ---
        if "province" not in args and args.get("service") != "idp":
            if "sindh" in q:
                args["province"] = "sindh"
            elif "punjab" in q:
                args["province"] = "punjab"

        # --- Vehicle inference ---
        if "vehicle" not in args:
            for v in ("motorcycle", "car", "rickshaw", "ltv", "htv", "tractor"):
                if v in q:
                    args["vehicle"] = v
                    break

        # --- PASSENGER-SPECIFIC: always fill pages + validity + processing ---
        # Even if the LLM returned nothing, we can extract these from the query.
        if args.get("service") == "passport":
            if "pages" not in args:
                m_pages = re.search(r"\b(36|72)[\s\-]?pages?\b", q)
                if m_pages:
                    args["pages"] = int(m_pages.group(1))
            if "validity_years" not in args:
                m_years = re.search(r"\b(\d+)[\s\-]?(?:year|yr)", q)
                if m_years and int(m_years.group(1)) in (5, 10):
                    args["validity_years"] = int(m_years.group(1))
            if "processing" not in args:
                if "urgent" in q:
                    args["processing"] = "urgent"
                elif "normal" in q or "regular" in q or "standard" in q:
                    args["processing"] = "normal"

        # --- CNIC extraction: card_type, service_type, speed ---
        if args.get("service") == "cnic":
            if "card_type" not in args:
                if "smart" in q or "smart nic" in q:
                    args["card_type"] = "smart_nic"
                elif "standard" in q or "cnic" in q:
                    args["card_type"] = "standard_cnic"
            if "service_type" not in args:
                if "first" in q or "new" in q:
                    args["service_type"] = "first"
                elif "duplicate" in q or "lost" in q:
                    args["service_type"] = "duplicate"
                elif "modif" in q:
                    args["service_type"] = "modification"
                else:
                    args["service_type"] = "renewal"
            if "speed" not in args:
                if "urgent" in q:
                    args["speed"] = "urgent"
                elif "executive" in q:
                    args["speed"] = "executive"
                elif "normal" in q or "regular" in q:
                    args["speed"] = "normal"

        # --- NICOP extraction: zone, speed ---
        if args.get("service") == "nicop":
            if "zone" not in args:
                if "zone a" in q or "zone-a" in q:
                    args["zone"] = "zone_a"
                elif "zone b" in q or "zone-b" in q:
                    args["zone"] = "zone_b"
            if "speed" not in args:
                if "urgent" in q:
                    args["speed"] = "urgent"
                elif "executive" in q:
                    args["speed"] = "executive"
                elif "normal" in q or "regular" in q:
                    args["speed"] = "normal"

        # --- Driving-licence "N-year [permanent] car/vehicle licence" ---
        svc_norm = args.get("service")
        if svc_norm in ("driving_license", "driving_licence", "driving license",
                        "driving licence", "dl", "licence", "license"):
            m_car = re.search(
                r"\b(\d+)[\s\-]?(?:year|yr)\s+(?:permanent\s+)?"
                r"(?:car|vehicle|motorcycle|motorbike|bike|rickshaw|tractor|ltv|htv)\s+"
                r"(?:licence|license)\b",
                q,
            )
            if m_car:
                v = int(m_car.group(1))
                if 1 <= v <= 10:
                    args["validity_years"] = v
                    args["licence_type"] = "permanent"
            elif "permanent" in q and "licence_type" not in args:
                args["licence_type"] = "permanent"

        # --- IDP: vehicle + years ---
        if args.get("service") == "idp":
            if "vehicle" in args:
                veh_raw = str(args["vehicle"]).lower()
                if veh_raw in ("motorcycle", "motorbike", "bike"):
                    args["vehicle"] = "motorcycle"
                elif veh_raw in ("car", "jeep"):
                    args["vehicle"] = "car"
            if "vehicle" not in args:
                for v_raw in ("motorcycle", "motorbike", "bike",
                              "car", "rickshaw", "jeep"):
                    if v_raw in q:
                        args["vehicle"] = (
                            "motorcycle" if v_raw in ("motorcycle", "motorbike", "bike")
                            else "car" if v_raw in ("car", "jeep")
                            else v_raw
                        )
                        break
            if "years" not in args and "validity_years" in args:
                args["years"] = args.pop("validity_years")
            if "years" not in args:
                m_years = re.search(r"\b(\d+)\s*(?:year|yr)s?\b", q)
                if m_years:
                    args["years"] = int(m_years.group(1))
            for f in ("province", "licence_type", "validity_years"):
                args.pop(f, None)

    if tool_name == "processing_date_calculator":
        if "start_date" not in args:
            m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", question)
            if m:
                args["start_date"] = m.group(1)
        if "working_days" not in args:
            if "service" not in args:
                if "passport" in q:
                    args["service"] = "passport"
                elif "cnic" in q or "nicop" in q or "nadra" in q:
                    args["service"] = "cnic"
                elif "licence" in q or "license" in q:
                    args["service"] = "driving_license"
            if "processing_mode" not in args:
                if "urgent" in q:
                    args["processing_mode"] = "urgent"
                elif "executive" in q:
                    args["processing_mode"] = "executive"
                elif "normal" in q:
                    args["processing_mode"] = "normal"

    return args


def _tool_source(tool_result: dict, start_rank: int) -> dict:
    """Synthetic source entry for a tool result, citable as [N]."""
    return {
        "rank": start_rank,
        "doc_id": f"TOOL:{tool_result.get('tool', 'tool')}",
        "title": f"{tool_result.get('tool', 'tool')} result",
        "category": "tool",
        "source_url": f"internal://tools/{tool_result.get('tool', 'tool')}",
        "published_date": datetime.now(timezone.utc).date().isoformat(),
        "chunk_id": f"{tool_result.get('tool', 'tool')}_result",
        "text": json.dumps(tool_result, indent=2),
        "score": 1.0,
        "type": "tool",
    }


def tool_node(state: AgentState) -> dict:
    question = state["question"]
    tool_name = state.get("tool_name") or "fee_calculator"
    t0 = time.time()

    args = _extract_tool_args(question, tool_name)
    if tool_name == "processing_date_calculator":
        result = _safe_call_tool(processing_date_calculator, args)
    else:
        result = _safe_call_tool(fee_calculator, args)

    trace = list(state.get("trace", []))
    trace.append({
        "node": "tool",
        "tool_name": tool_name,
        "args": args,
        "ok": result.get("ok", False),
        "total_or_date": result.get("total", result.get("completion_date")),
        "error": result.get("error"),
        "duration_s": round(time.time() - t0, 2),
    })
    return {"tool_name": tool_name, "tool_args": args, "tool_result": result, "trace": trace}


# ===========================================================================
#  Answer node
# ===========================================================================
def answer_node(state: AgentState) -> dict:
    question = state["question"]
    sources = list(state.get("sources", []))
    tool_result = state.get("tool_result")
    t0 = time.time()

    if tool_result is not None and tool_result.get("ok"):
        tool_src = _tool_source(tool_result, start_rank=len(sources) + 1)
        sources = sources + [tool_src]

    lines: list[str] = []
    for s in sources:
        header = (
            f"[{s['rank']}] {s['title']} ({s['doc_id']}, "
            f"published {s['published_date']})"
        )
        if s.get("type") == "tool":
            header += (
                "\n(The following is a deterministic tool computation; "
                "values are exact.)"
            )
        lines.append(header + "\n" + s.get("text", ""))
    context = "\n\n".join(lines)

    route = state.get("route", "retrieval")
    can_retry = bool(sources) and route in ("retrieval", "both", "tool")
    attempts = 3 if can_retry else 1
    answer = REFUSAL_SENTENCE
    state_error = state.get("error")
    used_attempts = 0

    for attempt in range(attempts):
        used_attempts = attempt + 1
        try:
            llm = get_llm()
            prompt = ANSWER_PROMPT.substitute(context=context, question=question)
            resp = llm.invoke(prompt)
            candidate = _clean_content(resp.content) or REFUSAL_SENTENCE
        except Exception as exc:
            state_error = f"answer LLM failed: {exc}"
            if attempt < attempts - 1:
                # 429 / transient — sleep long enough to cross a rate window,
                # then retry (which picks the next key in llm.py rotation)
                time.sleep(20.0 * (attempt + 1))
                continue
            answer = REFUSAL_SENTENCE
            break

        answer = candidate
        if not is_refusal(candidate):
            break
        if attempt < attempts - 1:
            time.sleep(3.0 * (attempt + 1))
    # Deterministic fallback (tool route only): if the LLM refused despite
    # a successful tool computation, use the tool's value directly. The tool
    # value IS the correct answer — no LLM synthesis needed. Protects against
    # rate limits, transient errors, and over-cautious refusals on questions
    # where the pipeline has already computed the exact answer.
    if is_refusal(answer) and route == "tool" and tool_result and tool_result.get("ok"):
        tname = tool_result.get("tool", "")
        if tname == "fee_calculator":
            cur = tool_result.get("currency", "PKR")
            amt = tool_result.get("total")
            if amt is not None:
                answer = f"{cur} {amt:,} [1]"
            elif tool_result.get("type") == "price_list":
                # Tool returned a price list — args were partial.
                # Answer with the options so the user gets *something* useful.
                opts = tool_result.get("options", [])
                if opts:
                    lines = []
                    for o in opts[:6]:
                        label = o.get("item") or (
                            f"pages={o.get('pages')} years={o.get('validity_years')} {o.get('processing')}"
                            if "pages" in o else
                            f"{o.get('speed', '')} {o.get('service_type', '')}".strip()
                        )
                        amount = o.get("fee_pkr") or o.get("fee_usd") or o.get("amount")
                        if amount is not None:
                            lines.append(f"{label}: {cur} {amount:,}")
                    if lines:
                        answer = "The fee depends on the options — here is the price list [1]:\n\n" + "\n".join(f"- {l}" for l in lines)
        elif tname == "processing_date_calculator":
            comp = tool_result.get("completion_date")
            if comp:
                answer = f"{comp} [1]"

    cited_sources = parse_citations(answer, sources)
    refusal = is_refusal(answer)

    trace = list(state.get("trace", []))
    trace.append({
        "node": "answer",
        "num_sources": len(sources),
        "cited_ranks": [s["rank"] for s in cited_sources],
        "is_refusal": refusal,
        "attempts": used_attempts,
        "duration_s": round(time.time() - t0, 2),
    })
    return {
        "context": context,
        "sources": sources,
        "answer": answer,
        "is_refusal": refusal,
        "cited_sources": cited_sources,
        "cited_ranks": [s["rank"] for s in cited_sources],
        "error": state_error,
        "trace": trace,
    }


# ===========================================================================
#  Verifier node
# ===========================================================================
def verifier_node(state: AgentState) -> dict:
    answer = state.get("answer", "")
    context = state.get("context", "")
    question = state["question"]
    t0 = time.time()

    supported: bool
    confidence = 0.0
    unsupported_claims: list[str] = []
    reason = ""

    if state.get("is_refusal"):
        supported, confidence, reason = True, 1.0, "refusal — trivially supported"
    elif not answer.strip():
        supported, confidence, reason = False, 0.0, "empty answer"
    else:
        try:
            llm = get_llm(max_tokens=400)
            prompt = VERIFIER_PROMPT.substitute(
                context=context, question=question, answer=answer
            )
            resp = llm.invoke(prompt)
            data = _extract_json(_clean_content(resp.content)) or {}
            supported = bool(data.get("supported", False))
            confidence = float(data.get("confidence", 0.0) or 0.0)
            unsupported_claims = list(data.get("unsupported_claims") or [])
            reason = "LLM verifier"
        except Exception as exc:
            supported, confidence = True, 0.5
            reason = f"verifier LLM failed, assumed supported: {exc}"

    verification = {
        "supported": supported,
        "confidence": confidence,
        "unsupported_claims": unsupported_claims[:3],
        "reason": reason,
    }
    trace = list(state.get("trace", []))
    trace.append({
        "node": "verifier",
        "supported": supported,
        "confidence": confidence,
        "unsupported_claims": len(unsupported_claims),
        "duration_s": round(time.time() - t0, 2),
    })
    return {"verification": verification, "trace": trace}


def prepare_retry_node(state: AgentState) -> dict:
    retries = int(state.get("retries", 0)) + 1
    trace = list(state.get("trace", []))
    trace.append({"node": "prepare_retry", "retries": retries})
    return {"retries": retries, "trace": trace}


# ===========================================================================
#  End nodes
# ===========================================================================
def out_of_scope_node(state: AgentState) -> dict:
    trace = list(state.get("trace", []))
    trace.append({"node": "out_of_scope", "refused": True})
    return {
        "answer": OUT_OF_SCOPE_ANSWER,
        "is_refusal": True,
        "context": "",
        "sources": [],
        "cited_sources": [],
        "cited_ranks": [],
        "verification": {
            "supported": True,
            "confidence": 1.0,
            "unsupported_claims": [],
            "reason": "out-of-scope refusal",
        },
        "trace": trace,
    }


# ===========================================================================
#  Conditional edge functions
# ===========================================================================
def after_router(state: AgentState) -> str:
    return state.get("route", "retrieval")


def after_tool(state: AgentState) -> str:
    if state.get("route") == "both":
        return "retrieval"
    tool_result = state.get("tool_result") or {}
    if not tool_result.get("ok", False):
        # Tool failed — fall back to retrieval so documents can answer.
        return "retrieval"
    return "answer"


def after_verifier(state: AgentState) -> str:
    ver = state.get("verification", {})
    if ver.get("supported", False):
        return "end"
    tool_ok = (state.get("tool_result") or {}).get("ok", False)
    if state.get("route") == "tool" and tool_ok:
        # Tool succeeded and its result is deterministic — retrying is pointless.
        return "end"
    if int(state.get("retries", 0)) >= int(state.get("max_retries", MAX_RETRIES)):
        return "end"
    return "retry"