"""
Prompt templates for AskAgent.

All prompts use string.Template with $placeholders. Curly braces inside the
JSON examples are literal text (string.Template only substitutes $name and
${name}), so they do not need escaping.

Self-check at the bottom:
    python config/prompts.py
prints 'OK: 8 templates verified' when every template substitutes cleanly.
"""
from string import Template


# ===========================================================================
#  Router (used by Stage 5)
# ===========================================================================
ROUTER_PROMPT = Template("""
You are the router for AskAgent, a Pakistan Citizen Services assistant.
The assistant covers passports, CNIC/NADRA, driving licences, and FBR tax filing.

Decide what the user's question needs:
- "retrieval": answer from the document corpus. Use this for factual questions
  about fees, deadlines, documents required, or procedures — even if the answer
  is a number or a date.
- "tool": needs an ARITHMETIC calculation the user cannot read from documents —
  e.g., a future date computed from a start date plus a working-days count.
  Do NOT use "tool" for a published deadline like "what is the tax filing
  deadline" — that is a fact in the documents, so use "retrieval".
- "both": needs documents AND a calculation (e.g., "documents and total fee").
- "out_of_scope": unrelated to Pakistani citizen services; politely decline.

Question: $question

Return ONLY valid JSON with this shape:
{"route": "retrieval" | "tool" | "both" | "out_of_scope",
 "tool_name": "fee_calculator" | "processing_date_calculator" | null,
 "reason": "short reason"}
""")

# ===========================================================================
#  Query rewrite (used by Stage 4 baseline and Stage 5 retrieval agent)
# ===========================================================================
QUERY_REWRITE_PROMPT = Template("""
Rewrite the user's question into a short, keyword-rich search query for a
document retrieval system about Pakistani citizen services.
Keep dates, categories, and document names.
Return ONLY the query text, no explanation.

Question: $question
""")


# ===========================================================================
#  Answer generation (used by Stage 4 baseline and Stage 5 answer node)
# ===========================================================================
ANSWER_PROMPT = Template("""
You are a careful Pakistani citizen-services assistant.
Answer the question using ONLY the context below.
Every factual sentence must end with a citation like [1] or [2].
If the context does not contain the answer, say exactly:
"I don't know based on the provided documents."
Do not invent fees, dates, or requirements.

Additional rules (these override the sentence above when they apply):
- If the context contains a TOOL result with ok=true, treat its numeric
  values as authoritative and cite it. Never say "the provided documents
  do not specify" a value that a TOOL result already provides.
- If a TOOL result and a document give different numbers for a fee, state
  BOTH values with separate citations, e.g.
  "the tool-computed value is Rs X [n]; the published schedule shows Rs Y [m]".
  Do not refuse in this case.
- If the question asks two things (e.g. documents AND a fee), answer BOTH.

Context:
$context

Question: $question

Answer:
""")


# ===========================================================================
#  Verifier (used by Stage 5 answer+verifier node)
# ===========================================================================
VERIFIER_PROMPT = Template("""
You are a strict verifier. Check whether the answer is supported by the context.

Context:
$context

Question: $question

Answer: $answer

Return ONLY valid JSON:
{"supported": true or false,
 "confidence": 0.0 to 1.0,
 "unsupported_claims": ["claim 1", "claim 2"]}
""")


# ===========================================================================
#  CRAG chunk grader (used by Stage 6 paper extension)
# ===========================================================================
CRAG_GRADER_PROMPT = Template("""
You are a retrieval grader for Corrective RAG.
Score this retrieved chunk for relevance to the question.
Score 0.0 means totally irrelevant, 1.0 means directly answers the question.

Question: $question

Chunk:
$chunk

Return ONLY valid JSON:
{"score": 0.0 to 1.0, "relevant": true or false, "reason": "short reason"}
""")


# ===========================================================================
#  LLM judges (used by Stage 8 evaluation)
# ===========================================================================
JUDGE_CORRECTNESS_PROMPT = Template("""
You are an exam grader. Compare the model answer with the reference answer.
Score correctness from 1 to 5:
5 = fully correct, 4 = mostly correct, 3 = partially correct,
2 = largely incorrect, 1 = completely wrong or irrelevant.

Question: $question
Reference answer: $reference
Model answer: $answer

Return ONLY valid JSON:
{"score": 1 to 5, "reason": "short reason"}
""")


JUDGE_FAITHFULNESS_PROMPT = Template("""
You are a faithfulness judge. Check whether every claim in the answer is
supported by the provided sources.
Score from 1 to 5:
5 = every claim supported, 1 = many unsupported claims.

Sources:
$sources

Answer: $answer

Return ONLY valid JSON:
{"score": 1 to 5, "reason": "short reason", "unsupported_claims": []}
""")


# ===========================================================================
#  Tool argument extractor (used by Stage 5 tool agent)
# ===========================================================================
TOOL_EXTRACT_PROMPT = Template("""
Extract the tool arguments from the question. Return ONLY valid JSON.

Question: $question

For fee_calculator use this shape:
{"tool": "fee_calculator",
 "service": "passport" or "cnic" or "nicop" or "driving_license" or "idp",
 "pages": 36 or 72 or null,
 "validity_years": 5 or 10 or null,
 "processing": "normal" or "urgent" or "executive" or null,
 "card_type": "smart_nic" or "standard_cnic" or null,
 "service_type": "first" or "renewal" or "modification" or "duplicate" or null,
 "speed": "normal" or "urgent" or "executive" or null,
 "zone": "zone_a" or "zone_b" or null,
 "province": "punjab" or "sindh" or null,
 "vehicle": "car" or "motorcycle" or "rickshaw" or "ltv" or "htv" or "psv" or "tractor" or null,
 "licence_type": "learner" or "permanent" or null,
 "years": integer or null}

For processing_date_calculator use this shape:
{"tool": "processing_date_calculator",
 "start_date": "YYYY-MM-DD",
 "working_days": integer or null,
 "service": "passport" or "cnic" or "idp" or null,
 "processing_mode": "normal" or "urgent" or "executive" or null,
 "include_weekends": true or false}
""")


# ===========================================================================
#  Self-check
# ===========================================================================
if __name__ == "__main__":
    _TESTS = [
        ("ROUTER_PROMPT",              ROUTER_PROMPT,              {"question": "Q"}),
        ("QUERY_REWRITE_PROMPT",       QUERY_REWRITE_PROMPT,       {"question": "Q"}),
        ("ANSWER_PROMPT",              ANSWER_PROMPT,              {"context": "C", "question": "Q"}),
        ("VERIFIER_PROMPT",            VERIFIER_PROMPT,            {"context": "C", "question": "Q", "answer": "A"}),
        ("CRAG_GRADER_PROMPT",         CRAG_GRADER_PROMPT,         {"question": "Q", "chunk": "CH"}),
        ("JUDGE_CORRECTNESS_PROMPT",   JUDGE_CORRECTNESS_PROMPT,   {"question": "Q", "reference": "R", "answer": "A"}),
        ("JUDGE_FAITHFULNESS_PROMPT",  JUDGE_FAITHFULNESS_PROMPT,  {"sources": "S", "answer": "A"}),
        ("TOOL_EXTRACT_PROMPT",        TOOL_EXTRACT_PROMPT,        {"question": "Q"}),
    ]

    print(f"Loaded {len(_TESTS)} prompt templates")

    failures = []
    for name, template, kwargs in _TESTS:
        try:
            out = template.substitute(**kwargs)
            for value in kwargs.values():
                if value not in out:
                    failures.append(f"{name}: substituted value {value!r} missing from output")
                    break
        except (KeyError, ValueError) as exc:
            failures.append(f"{name}: {type(exc).__name__}: {exc}")

    if failures:
        print("FAILED:")
        for f in failures:
            print(f"  - {f}")
        raise SystemExit(1)

    print(f"OK: {len(_TESTS)} templates verified")