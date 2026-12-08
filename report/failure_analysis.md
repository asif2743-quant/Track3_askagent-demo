# Part D — Failure Case Analysis

*Three failure cases demonstrating distinct failure modes.*


---

## Case 1: V1 hallucination on passport fee (Q001)

**System**: v1_naive  
**QID**: Q001  
**Type**: answerable  
**Judge correctness score**: 1  
**Faithfulness score**: None  

**Question**: What is the normal-service fee for a 36-page, 5-year e-passport in Pakistan?

**Reference answer**: 

**Model answer**: The normal‑service fee for a 36‑page, 5‑year e‑passport in Pakistan is **PKR 5,000**.

**Judge reason**: *The model answer gives an incorrect fee (5,000) whereas the reference states the correct fee is 9,000.*


### Why this is a failure

V1 has no retrieval. The LLM answered from parametric memory, which held an outdated / incorrect figure (PKR 5,000 vs the corpus value Rs 9,000). This is the canonical 'LLM does not know specific current facts' failure and is the main motivation for building the retrieval pipeline in V2/V3.


### What we learned

Specific numeric facts (fees, deadlines, form names) must come from the corpus, not from the model's memory. Even a large model produces confidently wrong numbers for jurisdictional specifics.


### Student analysis (expand to 2–3 sentences)

What bothered me most here is that V1 sounds completely sure of itself, and nothing in the answer hints that the number could be stale. Pakistan's passport fees changed when the e-passport schedule came in, so the model is most likely repeating an older, pre-e-passport figure from its training data. A citizen would pay or budget based on that Rs 5,000 and be wrong, which is the real reason V2 and V3 pull the answer from the corpus instead of the model's memory.


---

## Case 2: V2 partial answer on IDP fee (Q013)

**System**: v2_stage5  
**QID**: Q013  
**Type**: answerable  
**Judge correctness score**: 3  
**Faithfulness score**: 1  

**Question**: What is the fee for an International Driving Permit for a car in Punjab?

**Reference answer**: 

**Model answer**: The fee for a car International Driving Permit (IDP) in Punjab is **Rs 1,350 per year** [1].

**Judge reason**: *Model includes the base fee correctly but omits the additional Rs 480 courier delivery charge mentioned in the reference.*


### Why this is a failure

V2 retrieved the IDP fee (Rs 1,350 per year) but omitted the Rs 480 courier charge, so the total (Rs 1,830) is understated. The chunk that was retrieved contained the per-year fee but not the courier line. This is the classic chunk-based retrieval limitation: the fact is split across chunk boundaries and only one chunk made the top-k.


### What we learned

Answering a compound-fee question requires synthesising facts that may live in different chunks. Either larger chunks, or retrieving more chunks, or a query rewrite that names 'courier' would fix it. V3's corrective path (stochastic rewrite) fixed it on this run — see case 3.


### Student analysis (expand to 2–3 sentences)

This one shows that adding retrieval fixes the hallucination but doesn't make the answer complete. V2 found the right base fee, yet a person following it would still come up Rs 480 short at the counter, because the courier charge is a separate line that didn't make it into the top-k. The faithfulness score of 1 next to a correctness score of 3 also tells me the citation alone isn't enough to trust the answer, since [1] supports the Rs 1,350 but not the claim that this is the whole fee. That gap is what the corrective step in V3 is meant to close.


---

## Case 3: V3 judge sensitivity despite correct answer (Q023)

**System**: v3_crag  
**QID**: Q023  
**Type**: tool  
**Judge correctness score**: 3  
**Faithfulness score**: 2  
**Tool EM**: True  

**Question**: What is the total fee for a 5-year permanent motorcycle licence in Punjab?

**Reference answer**: 

**Expected tool value**: `None`

**Model answer**: The tool‑computed total for a five‑year permanent motorcycle licence in Punjab is **Rs 2,780** PKR [6].  

The published Punjab fee schedule lists the total cost for a permanent motorcycle licence (without a specified multi‑year validity) as **Rs 980** PKR [1].

**Judge reason**: *Provides the correct fee (2,780 PKR) but adds contradictory and irrelevant information about a different fee, reducing accuracy.*


### Why this is a failure

V3 answered Rs 2,780 correctly (tool_em = True), but the LLM judge scored correctness 3/5 instead of 5/5. V2 produced the same correct number and scored 5/5. The V3 answer was longer (retried once → 54s vs 38s) and the extra prose likely confused the judge. This is an evaluation-side failure, not a pipeline-side one.


### What we learned

LLM-as-judge is sensitive to answer formatting, not just correctness. Long answers with hedges or extra context can score lower than a terse correct answer. Mitigation: style constraints on the answer node, or judge prompts that emphasise extracting the number first. We report this openly because it affects the V3 vs V2 correctness comparison.


### Student analysis (expand to 2–3 sentences)

Reading it as a person, I can see why the judge hesitated. The answer gives the right Rs 2,780 first, then adds a second figure of Rs 980 that looks like it competes with it. The extra line is probably the one-year fee, so it is not strictly wrong, but it makes the answer less clear. So I'd call this partly judge noise and partly a real answer-quality issue: V3 should return one clear number and drop the side figure. It also means the V3 vs V2 correctness gap should be read with some caution, since a single case like this can move the average.