# Judge Verification Report

## Summary

**Questions checked**: 10
**Exact agreement (my score == judge score)**: 6/10 = 60%
**Within-1 agreement (|Δ| ≤ 1)**: 9/10 = 90%

**Interpretation**: For academic evaluation, within-1 agreement ≥ 80% is considered evidence that the LLM judge is reliable. We observed 90%.

## Per-question results

| # | System | QID | Type | My score | Judge score | Match | Note |
|---|---|---|---|---|---|---|---|
| 1 | V1 | Q001 | answerable | 1 | 1 | ✓ |  |
| 2 | V1 | Q008 | answerable | 3 | 5 | ✗ |  |
| 3 | V1 | Q002 | answerable | 3 | 2 | ~ |  |
| 4 | V2 | Q003 | answerable | 5 | 5 | ✓ |  |
| 5 | V2 | Q013 | answerable | 3 | 3 | ✓ |  |
| 6 | V2 | Q019 | tool | 5 | 5 | ✓ |  |
| 7 | V3 | Q004 | answerable | 4 | 5 | ~ |  |
| 8 | V3 | Q018 | answerable | 2 | 3 | ~ |  |
| 9 | V3 | Q020 | tool | 5 | 5 | ✓ |  |
| 10 | V3 | Q005 | answerable | 4 | 4 | ✓ |  |

## Notes on disagreements


### Q2: V1 Q008
- My score: **3**
- Judge score: **5**
- Judge reason: *The model answer correctly describes updating the CNIC address at a NADRA centre, lists required proof of residence, and matches the reference solution while providing additional accurate details.*

### Q3: V1 Q002
- My score: **3**
- Judge score: **2**
- Judge reason: *Includes the core documents (old passport, CNIC, fee receipt) but adds unnecessary items (photos, proof of residence) and omits the NICOP alternative, deviating from the reference answer.*

### Q7: V3 Q004
- My score: **4**
- Judge score: **5**
- Judge reason: *The model answer correctly describes both SMS and online tracking methods, matching the reference answer and providing accurate additional details.*

### Q8: V3 Q018
- My score: **2**
- Judge score: **3**
- Judge reason: *The model answer captures some key points like income threshold and ATL requirement, but omits several specific criteria from the reference (e.g., NTN, immovable property, vehicle over 1000cc, foreign*
