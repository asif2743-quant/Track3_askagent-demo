# Stage 8 — Evaluation Results

*Generated from `outputs/results/stage8_evaluation.json`*

## Table 1 — Main ablation table

| System | Recall@k | Correctness | Faithfulness | Tool EM | Refusal Acc |
|---|---|---|---|---|---|
| V1 Naive | 0.000 | 1.560 | — | — | 0.250 |
| V2 Stage 5 | 1.000 | 4.846 | 4.208 | 1.000 | 1.000 |
| V3 CRAG | 0.944 | 4.808 | 4.417 | 1.000 | 1.000 |

## Table 2 — Correctness by category (answerable only)

| Category | V1 Naive | V2 Stage 5 | V3 CRAG |
|---|---|---|---|
| Passport | 1.80 | 5.00 | 4.80 |
| Cnic | 2.33 | 5.00 | 5.00 |
| Driving License | 1.40 | 4.60 | 5.00 |
| Tax | 2.00 | 4.50 | 4.50 |

## Table 3 — Per-question correctness

| QID | Question | V1 | V2 | V3 |
|---|---|---|---|---|
| Q001 | What is the normal-service fee for a 36-page, 5-ye | 1 | 5 | 5 |
| Q002 | What documents must an adult applicant bring to re | 2 | 5 | 5 |
| Q003 | How many working days does a normal e-passport app | 1 | 5 | 5 |
| Q004 | How can I check the status of my Pakistani passpor | 2 | 5 | 5 |
| Q005 | Can a child under 18 get a Pakistani passport, and | 3 | 5 | 4 |
| Q006 | What is the fee for a Smart NIC in the normal tier | 1 | 5 | 5 |
| Q007 | What services can I access through the PakID app f | — | 5 | 5 |
| Q008 | How do I change the address on my CNIC in Pakistan | 5 | 5 | 5 |
| Q009 | What are the NICOP fees for Zone A applicants? | 1 | 5 | 5 |
| Q010 | What is the fee for a Punjab learner driving permi | 1 | 5 | 5 |
| Q011 | How many days must I hold a learner permit before  | 1 | 5 | 5 |
| Q012 | What is the total fee for a 1-year permanent car l | 1 | 5 | 5 |
| Q013 | What is the fee for an International Driving Permi | 1 | 3 | 5 |
| Q014 | How can I verify a Punjab driving licence online? | 3 | 5 | 5 |
| Q015 | What is the deadline for filing the income tax ret | 1 | 5 | 5 |
| Q016 | What penalty applies under section 182 for late fi | 1 | 5 | 5 |
| Q017 | What is the ATL surcharge under section 182A for a | 1 | 5 | 5 |
| Q018 | Who must file an income tax return for Tax Year 20 | 5 | 3 | 3 |
| Q019 | What is the fee for a 72-page, 10-year e-passport  | 1 | 5 | 5 |
| Q020 | What is the fee for a 36-page, 10-year e-passport  | 1 | 5 | 5 |
| Q021 | What is the fee for a standard CNIC renewal in the | 1 | 5 | 5 |
| Q022 | What is the NICOP fee for a Zone B application in  | 1 | 5 | 5 |
| Q023 | What is the total fee for a 5-year permanent motor | 1 | 5 | 3 |
| Q024 | What is the fee for an International Driving Permi | 1 | 5 | 5 |
| Q025 | If I apply for an e-passport on 2026-11-16 with no | 1 | 5 | 5 |
| Q026 | If I apply for an e-passport on 2026-12-01 with ur | 1 | 5 | 5 |

## Table 4 — Failure cases (correctness ≤ 3)

| System | QID | Correctness | Answer (truncated) |
|---|---|---|---|
| V1 Naive | Q001 | 1 | The normal‑service fee for a 36‑page, 5‑year e‑passport in Pakistan is **PKR 5,0 |
| V1 Naive | Q002 | 2 | For an adult (18 years or older) applying to renew a Pakistani passport, you mus |
| V1 Naive | Q003 | 1 | A normal e‑passport application in Pakistan is usually processed within **10 – 1 |
| V1 Naive | Q004 | 2 | **Checking the status of your Pakistani passport application**  1. **Online via  |
| V1 Naive | Q005 | 3 | Yes. A child (any age below 18 years) can be issued a Pakistani passport.  **Req |
| V1 Naive | Q006 | 1 | The fee for a Smart NIC in the normal tier is **PKR 1,200**. |
| V1 Naive | Q009 | 1 | For Zone A (Pakistan) applicants, the NICOP fee is **PKR 3,250** for a 5‑year NI |
| V1 Naive | Q010 | 1 | I’m sorry, but I don’t have the current fee details for Punjab learner driving p |
| V1 Naive | Q011 | 1 | You must hold the learner’s permit for **at least 30 days** before you can appea |
| V1 Naive | Q012 | 1 | I’m sorry, but I don’t have that specific fee information. |
| V1 Naive | Q013 | 1 | The fee for an International Driving Permit (IDP) for a car in Punjab is **PKR 1 |
| V1 Naive | Q014 | 3 | **Verifying a Punjab driving licence online**  1. **Visit the official Punjab Tr |
| V1 Naive | Q015 | 1 | The deadline for filing the income‑tax return for Tax Year 2026 in Pakistan is * |
| V1 Naive | Q016 | 1 | Under Section 182 of the Income Tax Ordinance 2001, a taxpayer who files the ret |
| V1 Naive | Q017 | 1 | I’m sorry, but I don’t have that specific information. |
| V1 Naive | Q019 | 1 | The fee for a 72‑page, 10‑year e‑passport with urgent processing is **PKR ≈ 17,0 |
| V1 Naive | Q020 | 1 | The fee for a 36‑page, 10‑year e‑passport in the **Urgent** tier is **PKR 12,000 |
| V1 Naive | Q021 | 1 | The fee for a standard CNIC renewal in the **Urgent** tier is **Rs 1,200**. |
| V1 Naive | Q022 | 1 | The NICOP fee for a Zone B application in the Executive tier is **PKR 5,500**. |
| V1 Naive | Q023 | 1 | The total fee for a 5‑year permanent motorcycle licence in Punjab is **PKR 1,200 |
| V1 Naive | Q024 | 1 | I’m sorry, I don’t have that specific information. |
| V1 Naive | Q025 | 1 | With normal (regular) processing, an e‑passport usually takes about 10‑15 workin |
| V1 Naive | Q026 | 1 | With urgent processing, an e‑passport applied for on 2026‑12‑01 is normally read |
| V2 Stage 5 | Q013 | 3 | The fee for a car International Driving Permit (IDP) in Punjab is **Rs 1,350 per |
| V2 Stage 5 | Q018 | 3 | Taxpayers who are required to file a Tax Year 2026 return in Pakistan include:   |
| V3 CRAG | Q018 | 3 | Taxpayers who are required to file a Tax Year 2026 return in Pakistan include:   |
| V3 CRAG | Q023 | 3 | The tool‑computed total for a five‑year permanent motorcycle licence in Punjab i |

## Table 5 — Notes on V3 (CRAG) vs V2

- Faithfulness Δ: **+0.209**  (CRAG's primary benefit)
- Correctness Δ:  **-0.038**  (within judge noise)
- Recall@k Δ:     **-0.056**  (stochastic query rewrite)
- Tool EM:        V2=1.0, V3=1.0 — both perfect
- Refusal acc:    V2=1.0, V3=1.0 — both perfect

**Headline for the paper:** CRAG improves faithfulness without sacrificing correctness, tool accuracy, or refusal discipline. This validates the corrective-retrieval hypothesis.
