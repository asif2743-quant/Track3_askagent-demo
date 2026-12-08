"""
Streamlit live demo for AskAgent.
Deploy to Streamlit Community Cloud with GROQ_API_KEY as a secret.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

# ---------------------------------------------------------------------------
# Resolve project root and make src importable
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Read secrets (Streamlit Cloud) or fall back to .env (local)
# ---------------------------------------------------------------------------
try:
    if "GROQ_API_KEY" in st.secrets:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
except Exception:
    pass  # local run: .env is loaded by config.settings

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AskAgent — Pakistan Citizen Services",
    page_icon="🇵🇰",
    layout="centered",
)

st.title("AskAgent — Pakistan Citizen Services")
st.caption(
    "Agentic RAG over 36 curated documents. Answers cite sources as [1], [2], … "
    "Out-of-scope questions are politely declined."
)

# ---------------------------------------------------------------------------
# Lazy imports so the UI renders before the heavy FAISS + model load
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading retrieval index and models…")
def load_agent():
    from src.agents.graph import run_agent  # noqa: WPS433
    return run_agent

run_agent = load_agent()

# ---------------------------------------------------------------------------
# Example questions
# ---------------------------------------------------------------------------
EXAMPLES = [
    "What is the normal-service fee for a 36-page, 5-year e-passport?",
    "What is the total fee for a 5-year permanent motorcycle licence in Punjab?",
    "What is the deadline for filing income tax return for Tax Year 2026?",
    "What is the weather in Lahore today?",
    "What is the deadline for filing a sales tax return in Pakistan?",
]

st.sidebar.header("Try an example")
if "question" not in st.session_state:
    st.session_state.question = ""

for ex in EXAMPLES:
    if st.sidebar.button(ex, use_container_width=True):
        st.session_state.question = ex

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
question = st.text_input(
    "Your question",
    value=st.session_state.question,
    placeholder="e.g. What documents do I need for a Punjab learner permit?",
)
st.session_state.question = question

if st.button("Ask AskAgent", type="primary") and question.strip():
    with st.spinner("Thinking…"):
        try:
            state = run_agent(question.strip())
        except Exception as exc:
            st.error(f"Agent error: {exc}")
            st.stop()

    answer = state.get("answer", "")
    route = state.get("route", "?")
    cited = state.get("cited_ranks", [])
    sources = state.get("sources", [])
    is_ref = state.get("is_refusal", False)

    st.subheader("Answer")
    st.markdown(answer)

    col1, col2, col3 = st.columns(3)
    col1.metric("Route", route)
    col2.metric("Citations", ", ".join(f"[{r}]" for r in cited) if cited else "—")
    col3.metric("Refusal", "yes" if is_ref else "no")

    if sources:
        with st.expander("Sources"):
            for s in sources:
                st.markdown(
                    f"**[{s['rank']}]** {s.get('title','')}  \n"
                    f"`{s.get('doc_id','')}` · {s.get('published_date','')}  \n"
                    f"<{s.get('source_url','')}>",
                    unsafe_allow_html=True,
                )

    with st.expander("Debug (route, tool, sources)"):
        st.json({
            "route": route,
            "tool_name": state.get("tool_name"),
            "tool_args": state.get("tool_args"),
            "tool_result": state.get("tool_result"),
            "num_sources": len(sources),
            "source_doc_ids": [s.get("doc_id") for s in sources],
            "is_refusal": is_ref,
            "answer_length": len(answer),
        })

st.divider()
st.caption(
    "AskAgent is a research prototype. Always verify fees and deadlines on the "
    "official DGIP / NADRA / DLIMS / FBR websites before acting."
)