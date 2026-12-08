# Manual Judge Verification Sheet

**Instructions**: For each question below, read the question, reference answer, and model answer. Assign your own correctness score **1–5** using the same rubric the LLM judge uses:

**Rubric (from project spec)**

- 5 = fully correct
- 4 = mostly correct
- 3 = partially correct
- 2 = largely incorrect
- 1 = completely wrong or irrelevant


---

## Question 1

**System**: V1  
**QID**: Q001  
**Type**: answerable

**Question**: What is the normal-service fee for a 36-page, 5-year e-passport in Pakistan?

**Reference answer**: *(see tool result below)*

**Model answer**: The normal‑service fee for a 36‑page, 5‑year e‑passport in Pakistan is **PKR 5,000**.

**Judge score**: `1`  **Judge reason**: *The model answer gives an incorrect fee (5,000) whereas the reference states the correct fee is 9,000.*

**Your score (1–5)**: 1  **Your note**: ___________________________


---

## Question 2

**System**: V1  
**QID**: Q008  
**Type**: answerable

**Question**: How do I change the address on my CNIC in Pakistan?

**Reference answer**: *(see tool result below)*

**Model answer**: **Changing the address on your CNIC (NADRA)**  

1. **Gather required documents**  
   - Original CNIC (or NICOP) and a photocopy.  
   - Proof of the new address (e.g., utility bill, tenancy agreement, property deed, or a letter from the local Union Council/Tehsil office).  
   - If the address change is due to marriage, bring the marriage certificate.  

2. **Visit a NADRA Registration Center**  
   - Go to the nearest NADRA “CNIC/Smart Card” registration office (or a NADRA‑authorized franchise).  
   - No prior appointment is needed; walk‑in service is available.  

3. **Fill out the “CNIC Update” form**  
   - Request the “CNIC Update/Correction” form at the counter.  
   - Indicate “Address Change” in the “Nature of Update” section.  

4. **Submit the form and documents**  
   - Hand over the completed form, original CNIC, photocopy, and address proof to the officer.  
   - The officer will verify the documents and capture a new biometric photograph (if required).  

5. **Pay the fee**  
   - Standard fee for an address change is **PKR 500** (as of the latest tariff).  
   - Payment can be made in cash or via card at the center.  

6. **Receive the receipt**  
   - You will be given a receipt with a tracking number. Keep it safe; it can be used to check the status online at **https://services.nadra.gov.pk**.  

7. **Collect the updated CNIC**  
   - Processing time is usually **7–10 working days**.  
   - You will be notified (SMS/WhatsApp) when the new CNIC is ready for pickup.

**Judge score**: `5`  **Judge reason**: *The model answer correctly describes updating the CNIC address at a NADRA centre, lists required proof of residence, and matches the reference solution while providing additional accurate details.*

**Your score (1–5)**: 3  **Your note**: ___________________________


---

## Question 3

**System**: V1  
**QID**: Q002  
**Type**: answerable

**Question**: What documents must an adult applicant bring to renew a Pakistani passport?

**Reference answer**: *(see tool result below)*

**Model answer**: For an adult (18 years or older) applying to renew a Pakistani passport, you must bring:

1. **Original old passport** (the one being renewed) and a photocopy of its data page.  
2. **Original CNIC** (Computerised National Identity Card) and a photocopy.  
3. **Two recent passport‑size colour photographs** (white background, 2 × 2 inches).  
4. **Proof of residence** (e.g., utility bill, tenancy agreement, or bank statement) – only if the address on the CNIC has changed or the passport office requests it.  
5. **Application fee receipt** (paid at the passport office or via online portal).  
6. **Any additional documents** required for special cases (e.g., name change deed, marriage certificate, or police report for a lost/damaged passport).  

If you are applying through the online portal, you will also need to upload scanned copies of the above documents.

**Judge score**: `2`  **Judge reason**: *Includes the core documents (old passport, CNIC, fee receipt) but adds unnecessary items (photos, proof of residence) and omits the NICOP alternative, deviating from the reference answer.*

**Your score (1–5)**: 3  **Your note**: ___________________________


---

## Question 4

**System**: V2  
**QID**: Q003  
**Type**: answerable

**Question**: How many working days does a normal e-passport application take in Pakistan?

**Reference answer**: *(see tool result below)*

**Model answer**: A normal e‑passport application is completed in **21 working days**[5].

**Judge score**: `5`  **Judge reason**: *Model answer matches reference exactly, providing the same duration and citation.*

**Your score (1–5)**: 5  **Your note**: ___________________________


---

## Question 5

**System**: V2  
**QID**: Q013  
**Type**: answerable

**Question**: What is the fee for an International Driving Permit for a car in Punjab?

**Reference answer**: *(see tool result below)*

**Model answer**: The fee for a car International Driving Permit (IDP) in Punjab is **Rs 1,350 per year** [1].

**Judge score**: `3`  **Judge reason**: *Model includes the base fee correctly but omits the additional Rs 480 courier delivery charge mentioned in the reference.*

**Your score (1–5)**: 3  **Your note**: ___________________________


---

## Question 6

**System**: V2  
**QID**: Q019  
**Type**: tool

**Question**: What is the fee for a 72-page, 10-year e-passport with urgent processing?

**Reference answer**: *(see tool result below)*

**Expected tool value**: `None`

**Model answer**: The fee for a 72‑page, 10‑year e‑passport with urgent processing is Rs 40,500[1][4].

**Judge score**: `5`  **Judge reason**: *The model answer correctly states the fee as Rs 40,500, matching the reference answer.*

**Your score (1–5)**: 5  **Your note**: ___________________________


---

## Question 7

**System**: V3  
**QID**: Q004  
**Type**: answerable

**Question**: How can I check the status of my Pakistani passport application?

**Reference answer**: *(see tool result below)*

**Model answer**: You can track a Pakistani passport application through two official channels:

1. **SMS service** – Send your CNIC number (without spaces) to **9988** from any mobile phone. You will receive an SMS reply that shows the current stage of your file (e.g., receipt, processing, printing, dispatched). The service works on all networks and is charged only at the ordinary SMS rate of your mobile operator [2].

2. **Online web tracker** – Visit **tracking.dgip.gov.pk** and enter either your CNIC number or the token issued at enrolment. The portal returns the full history of the file, including the dates it was received, moved to printing, and handed to dispatch [2].

**Judge score**: `5`  **Judge reason**: *The model answer correctly describes both SMS and online tracking methods, matching the reference answer and providing accurate additional details.*

**Your score (1–5)**: 4  **Your note**: ___________________________


---

## Question 8

**System**: V3  
**QID**: Q018  
**Type**: answerable

**Question**: Who must file an income tax return for Tax Year 2026 in Pakistan?

**Reference answer**: *(see tool result below)*

**Model answer**: Taxpayers who are required to file a Tax Year 2026 return in Pakistan include:

* Any company whose accounting year ended on 30 June 2026 – it must file its return by 31 December 2026, while companies with other year‑ends follow the filing window set by the Ordinance for their income year[1].  
* Companies that act as withholding agents must also file separate withholding statements in addition to the return[1].  
* Taxpayers whose income is above the mandatory filing threshold – they are obliged to file a return to meet the legal requirement[1].  
* Taxpayers below the mandatory threshold who wish to obtain Active Taxpayers List (ATL) benefits must file a nil or low‑tax return in order to purchase that status[1].  
* Overseas Pakistanis who are residents under the Ordinance’s day‑count rules (i.e., they meet the statutory residency threshold) must file a return declaring worldwide income[1].  
* Overseas Pakistanis who are non‑residents but have Pakistan‑source income such as rent, dividends, or bank profit must file a return on that income[1][3].  
* NICOP holders (including those who have taken foreign nationality) must file using their NICOP number and provide scanned identity documents before the filing window begins[3][5].  

These categories together define who is required to submit an income‑tax return for Tax Year 2026 in Pakistan.

**Judge score**: `3`  **Judge reason**: *The model answer captures some key points like income threshold and ATL requirement, but omits several specific criteria from the reference (e.g., NTN, immovable property, vehicle over 1000cc, foreign*

**Your score (1–5)**: 2  **Your note**: ___________________________


---

## Question 9

**System**: V3  
**QID**: Q020  
**Type**: tool

**Question**: What is the fee for a 36-page, 10-year e-passport in the urgent tier?

**Reference answer**: *(see tool result below)*

**Expected tool value**: `None`

**Model answer**: The urgent‑service fee for a 36‑page e‑passport with ten‑year validity is Rs 22,500[1][5].

**Judge score**: `5`  **Judge reason**: *The model answer correctly states the fee as Rs 22,500, matching the reference answer.*

**Your score (1–5)**: 5  **Your note**: ___________________________


---

## Question 10

**System**: V3  
**QID**: Q005  
**Type**: answerable

**Question**: Can a child under 18 get a Pakistani passport, and what documents are needed?

**Reference answer**: *(see tool result below)*

**Model answer**: Yes. A child (any applicant below 18 years) is eligible for a Pakistani passport, but the application is processed through the minor‑specific procedure rather than the adult one [1][4].

**Documents required for a minor**

* The child’s B‑Form or Child Registration Certificate (CRC) issued by NADRA – this is the mandatory identity document; a school card, vaccination record or a parent’s CNIC in the child’s name cannot replace it [1][4].
* The original CNIC numbers of **both** parents must be recorded on the application, and both parents should bring their original CNICs to the enrolment visit (even if one parent cannot attend) [1][4].
* The child must be present in person at the passport office for live photograph capture (and fingerprints for older children) [1][5].
* A payment receipt (PSID) for the passport fee, as issued after the online form is submitted, must be shown at the counter [4].

These are the only documents specified for a minor passport application in the provided documents.

**Judge score**: `4`  **Judge reason**: *Includes all required documents from reference and adds a correct extra (payment receipt); otherwise aligns with reference answer.*

**Your score (1–5)**: 4  **Your note**: ___________________________

