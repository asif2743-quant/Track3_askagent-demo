#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 - Data collection for AskAgent (CS5004 Advanced Generative AI, Track 3).

Builds the document corpus for the "Citizen Services Guide": 36 fully written
articles, 9 per category, covering Pakistani citizen services (passport, cnic,
driving_license, tax). Each article is a self-contained 400-500 word text.

Outputs written under the project root:
    data/raw/<category>/<doc_id>.md          raw markdown per document
    data/processed/corpus.jsonl              one JSON record per line
    data/metadata.csv                        doc_id..word_count metadata
    notebooks/Stage1_Data_Collection.ipynb   generated walkthrough notebook

Self-contained: imports only config.settings (optional), csv, json, pathlib
and collections.Counter. No network access and no API keys. When the module
is imported with the project root on sys.path (as the generated notebook
does), config.settings provides ROOT / RAW_DIR / PROCESSED_DIR; when run
directly as a script, canonical project-root defaults are used instead.

Run:
    python scripts/stage1_collect_data.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

try:  # prefer the project's central settings when they are importable
    from config import settings as _settings

    PROJECT_ROOT = Path(_settings.ROOT).resolve()
    DATA_DIR = Path(getattr(_settings, "DATA_DIR", PROJECT_ROOT / "data"))
    RAW_DIR = Path(_settings.RAW_DIR)
    PROCESSED_DIR = Path(_settings.PROCESSED_DIR)
    METADATA_CSV = Path(getattr(_settings, "METADATA_CSV", DATA_DIR / "metadata.csv"))
except Exception:  # canonical layout relative to this file
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DIR = DATA_DIR / "raw"
    PROCESSED_DIR = DATA_DIR / "processed"
    METADATA_CSV = DATA_DIR / "metadata.csv"

NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "Stage1_Data_Collection.ipynb"
CORPUS_JSONL = PROCESSED_DIR / "corpus.jsonl"

CATEGORIES = ("passport", "cnic", "driving_license", "tax")
MIN_WORDS = 400
MAX_WORDS = 500
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 40
METADATA_FIELDS = (
    "doc_id",
    "category",
    "title",
    "source_url",
    "published_date",
    "file_path",
    "word_count",
)

# ==========================================================================
#  Document corpus - 36 documents, 9 per category, in fixed order.
#  Facts follow the verified Pakistan-2026 fact sheet (DGIP, NADRA, DLIMS /
#  Dastak, FBR). Do not change the figures without re-verifying sources.
# ==========================================================================

DOCUMENTS: list[dict] = [

    # ----------------------------- passport (DGIP) -----------------------------

    {
        "doc_id": "PASS-001",
        "category": "passport",
        "title": "Pakistan e-Passport Fee Schedule 2026: Pages, Validity and Processing Categories",
        "source_url": "https://gopunjab.pk/passport-fee-pakistan/",
        "published_date": "2026-10-15",
        "text": """From 15 October 2026, the Directorate General of Immigration and Passports issues an electronic passport, or e-passport, for every new application in Pakistan, replacing the machine-readable passport (MRP) used until now. The booklet carries an embedded chip holding the holder's biometric data, and the fee depends on two choices made at application: the number of pages, 36 or 72, and the validity period, five or ten years. Urgent service costs about two-thirds more than normal service at every page and validity combination.

For the 36-page booklet with five-year validity, the normal fee is Rs 9,000 and the urgent fee is Rs 15,000. Extending the same 36-page booklet to ten-year validity raises the amounts to Rs 13,500 for normal processing and Rs 22,500 for urgent processing. These four figures cover the booklet that most applicants for ordinary travel select at urban passport offices.

The 72-page booklet costs more because it holds twice the visa pages for frequent travellers. A 72-page, five-year e-passport costs Rs 16,500 in the normal category and Rs 27,000 in the urgent category. The ten-year version of the same booklet costs Rs 24,750 for normal service and Rs 40,500 for urgent service. Applicants who travel several times a year usually recover the difference because the booklet fills slowly.

Two legacy options have disappeared from the 2026 schedule. The 100-page passport is no longer issued in the e-passport series, so applicants who preferred it must now select the 72-page booklet. The Fast Track service, which once shortened the queue for a premium, is not available for e-passports, and only the normal and urgent categories remain.

Every fee on this schedule is collected cashlessly. Since July 2026, DGIP accepts no cash at its counters: the applicant generates a Payment Slip ID (PSID) after submitting the online form and pays it through 1Bill, a QR code, or a bank's mobile application. The printed amounts already include all standard charges, and no separate service fee is collected at the passport office window.

Processing speed is tied to the same choice. Normal applications are completed in 21 working days, while urgent applications are completed in 5 working days. An applicant who needs a 36-page, ten-year booklet quickly therefore pays Rs 22,500 and holds the passport within roughly one week, while the same booklet at normal speed costs Rs 13,500 and takes about three weeks.

The complete table is published on the DGIP website and mirrored on the Punjab citizen portal, and travellers should confirm the figures there before generating a payment slip, because the ministry revises amounts through official notifications. Payment is made only after the category is chosen, because the PSID amount cannot be edited afterwards.""",
    },
    {
        "doc_id": "PASS-002",
        "category": "passport",
        "title": "Documents Required for a Pakistani Passport: Adults and Minors in 2026",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-10-08",
        "text": """An adult applicant for a Pakistani passport in 2026 needs a short, fixed set of documents. An applicant aged 18 or above must hold a valid Computerised National Identity Card (CNIC) issued by NADRA, because the passport record is built directly from the NADRA database. Applicants below 18 cannot apply in their own name and follow the minor procedure. First-time applicants bring the original CNIC and a photocopy; an applicant renewing also presents the existing passport.

Payment proof is part of the set. After the online form is submitted on the DGIP portal, the system issues a Payment Slip ID (PSID) that must be paid cashlessly through 1Bill, a QR code, or mobile banking. The paid receipt is shown at the counter next to the CNIC, and applications without payment proof are not enrolled for biometrics. Fee amounts follow the published schedule, from Rs 9,000 for a 36-page five-year normal booklet to Rs 40,500 for a 72-page ten-year urgent booklet.

For minors the list is different and stricter. A child applicant must provide a B-Form or Child Registration Certificate (CRC) issued by NADRA, and the CNIC numbers of both parents must be recorded on the application. The child must be present in person at the passport office so the photograph and fingerprints can be captured; this rule applies even to infants.

Both parents' CNIC numbers are recorded even when only one parent accompanies the child, so the attending parent should carry both original CNICs for verification. A NADRA Juvenile Card can be carried as an additional identity document for an older child, but it does not replace the mandatory B-Form or CRC in any category. Guardians other than parents should contact the centre in advance, because guardianship papers are checked case by case.

Data consistency matters more than paperwork volume. The name, date of birth, and parents' names printed on the CNIC or B-Form must match exactly what is entered online, because the e-passport chip is written from this data. Mismatches discovered at the counter force the applicant to correct the NADRA record first and return with updated documents. The counter staff verify the original CNIC against the data entered online before accepting the file.

Renewal applicants present the same core set: a valid CNIC, the existing passport, and the paid PSID receipt. Online renewal through onlinemrp.dgip.gov.pk is reserved for passports inside their final 12 months, with every personal field unchanged; any change of name or date of birth requires an in-person visit with the supporting NADRA documents. Applicants should confirm the current list on the official website before travelling to a centre. Keep the old passport until the new booklet is collected, because embassies often ask for both during visa processing.""",
    },
    {
        "doc_id": "PASS-003",
        "category": "passport",
        "title": "How to Apply for a Pakistani e-Passport: Step-by-Step Process 2026",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The application for a Pakistani e-passport in 2026 runs from an online form to a cashless fee and a single enrolment visit. Step one: open the DGIP e-services portal, create an account, and fill in the application exactly as the data appears on the CNIC, including the spelling of the name and the date of birth. Select 36 or 72 pages, five or ten years of validity, and the normal or urgent category. Fields marked mandatory cannot be left blank, and the portal rejects entries that disagree with the NADRA record.

Step two: pay the fee. The portal generates a Payment Slip ID (PSID) showing the exact amount for the chosen booklet: Rs 9,000 at the bottom of the 2026 schedule and Rs 40,500 at the top. Since July 2026 the fee is paid only through cashless channels: 1Bill from any bank's mobile app or ATM, a QR code, or internet banking. Keep the paid receipt, because the counter will not accept an unpaid slip.

Step three: visit the passport office with the original CNIC, its photocopy, and the paid PSID receipt. Take a token at the entrance and wait for the enrolment desk, where the operator captures a live photograph, rolls the fingerprints, and records the signature that goes onto the chip. Minors attend with both parents, the child's B-Form or CRC, and both parents' CNICs, and the child must be present in person.

Step four: verification and processing. The file moves through data verification, printing, and dispatch. Normal applications finish in 21 working days and urgent applications in 5 working days; there is no Fast Track category for e-passports in 2026, so the urgent fee is the fastest option that can be bought. Applicants should keep the token until collection, because the token number links the file to every tracking query.

Step five: track the file. Send the CNIC number by SMS to 9988, or open tracking.dgip.gov.pk and enter the CNIC or token number. The status page shows each stage, from receipt through printing to dispatch, so there is no need to call the office for updates.

Step six: collect the booklet. The passport is handed over in person at the issuing office against the original CNIC and the collection token. Check the spelling of the name, the date of birth, the number of pages, and the validity dates before leaving the counter, because corrections after collection are slow and disruptive.

Applicants who qualify for online renewal skip steps three to six entirely. The onlinemrp.dgip.gov.pk portal accepts a renewal only when the existing passport expires within 12 months and no personal data has changed; the renewed e-passport is then delivered or collected under the instructions shown on the portal.""",
    },
    {
        "doc_id": "PASS-004",
        "category": "passport",
        "title": "Pakistan Passport Processing Times 2026: Normal and Urgent Categories Explained",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-10-15",
        "text": """In 2026 the Directorate General of Immigration and Passports completes ordinary passport applications in two fixed speeds: 21 working days for the normal category and 5 working days for the urgent category. Both clocks run in working days, so weekends and public holidays are excluded from the count. The clock starts once the file is enrolled at the passport office, not when the fee is paid online. Urgent files are therefore suitable for travellers with confirmed tickets, while normal files suit routine renewals planned months ahead.

Urgent service costs a premium for the shorter wait. A 36-page, five-year booklet costs Rs 9,000 normally and Rs 15,000 urgently, so the sixteen-working-day saving is bought for Rs 6,000. For the ten-year version of the same booklet the pair is Rs 13,500 and Rs 22,500, a difference of Rs 9,000 for the identical five-day turnaround. Travel agents often quote these pairs when advising clients with fixed departure dates.

Larger and longer booklets follow the same timing. The 72-page, five-year combination costs Rs 16,500 normal and Rs 27,000 urgent, and the 72-page, ten-year combination costs Rs 24,750 normal and Rs 40,500 urgent. Processing days do not change with pages or validity; a 72-page urgent file is promised in the same 5 working days as a 36-page urgent file. Applicants choosing between the two urgent prices should note that pages and validity affect only the fee, never the waiting period.

No faster option exists above urgent. The Fast Track service is not available for e-passports in 2026, and the 100-page booklet has been discontinued, so travellers with near-term flights can only buy the urgent category. Applicants whose departure falls inside the 5-day window should still build in a buffer, because the promise counts working days only. The published schedule at dgip.gov.pk lists the same two speeds for every booklet size.

Since 15 October 2026 every new application, including first-time files, is issued as an e-passport, and both processing categories apply to it. Minors follow the same timelines, provided the child attends the enrolment visit with the B-Form or CRC and both parents' CNIC numbers. Renewal files submitted on onlinemrp.dgip.gov.pk enter the same 21-day or 5-day queues as counter applications. Urgent renewals are likewise accepted online under the same 12-month and no-data-change conditions.

Progress can be checked without visiting the office: the SMS service on 9988 and the tracking.dgip.gov.pk portal report the current stage of the file. If a normal file is still short of the printing stage near the end of the 21 working days, the applicant should raise the delay at the issuing centre with the token number in hand. A receipt of the complaint, or at least the reference shown on the portal, should be kept for follow-up.""",
    },
    {
        "doc_id": "PASS-005",
        "category": "passport",
        "title": "How to Track a Pakistani Passport Application: SMS 9988 and Online Portal",
        "source_url": "https://tracking.dgip.gov.pk/",
        "published_date": "2026-10-08",
        "text": """Two official channels report the status of a Pakistani passport application in 2026: an SMS service on 9988 and the web tracker at tracking.dgip.gov.pk. Both are operated by the Directorate General of Immigration and Passports, both work for normal and urgent files, and both become active once the application has been enrolled at a passport office. The service covers every category on the 2026 fee schedule, from a Rs 9,000 normal booklet to a Rs 40,500 urgent one.

The SMS route is the simplest. The applicant sends the CNIC number to 9988 from any mobile phone and receives a reply showing the current stage of the file, such as receipt, processing, printing, or dispatched. The service is charged at ordinary SMS rates by the mobile operator, and it works on every network. If the reply shows an error, the applicant should recheck that the CNIC number was sent without spaces.

The web route carries more detail. Opening tracking.dgip.gov.pk and entering the CNIC number, or the token issued at enrolment, returns the full history of the file: the date it was received, the date it moved to printing, and the date it was handed to dispatch. Keeping the token slip from the enrolment visit makes these lookups precise. The same page is useful after collection is delayed, because it shows whether the booklet is waiting at the office.

The stages map onto the promised turnaround. A normal file should reach printing well inside 21 working days and an urgent file within 5 working days, so a status that stays unchanged after those windows signals a delay worth pursuing. Dispatch or readiness for collection is the final stage before the booklet is handed over at the counter. Applicants can compare the displayed stage with the promised timeline before deciding whether to escalate.

If the tracker shows no movement, the applicant should take the token number and paid PSID receipt to the issuing centre rather than repeat SMS queries. For minor applications, where the child may not hold a CNIC, parents use the details on the enrolment token to follow the file, since the 9988 SMS lookup runs on the CNIC number. Repeated SMS checks on the same day return the same stage, because updates appear as the file physically moves.

Tracking does not change the collection rules. The finished passport is released in person at the issuing office against the original CNIC and the collection token, and the person named in the booklet should ideally collect it. Checking the tracker before travelling to the centre avoids wasted trips when the file is still at the printing stage.

Applications renewed online through onlinemrp.dgip.gov.pk are tracked on the same two channels, and the portal itself lists the delivery status of the renewed booklet.""",
    },
    {
        "doc_id": "PASS-006",
        "category": "passport",
        "title": "Passport for Minors in Pakistan: B-Form, Parental CNICs and Presence Rules",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-10-08",
        "text": """A minor, defined as any applicant below 18, can hold a Pakistani passport, but the file is built differently from an adult application. The mandatory identity document is the B-Form or Child Registration Certificate (CRC) issued by NADRA; a school card, a vaccination record, or a parent's CNIC in the child's name does not substitute for it. Without the B-Form or CRC the counter cannot open the file. The child's name and date of birth on the B-Form must match the online application letter for letter.

Both parents' CNIC numbers must be recorded on the application, and both parents should carry their original CNICs to the enrolment visit even when one of them cannot attend. The counters use these numbers to link the child's file to the family registered in the NADRA database, so an outdated family record should be corrected at NADRA before the passport visit. Where the family record shows old addresses, updating NADRA first prevents the passport data from inheriting the mismatch.

The child must be present in person at the passport office. The operator captures a live photograph and, for older children, fingerprints; infants and toddlers are photographed while held upright. The presence rule has no exemption, so families should plan the visit for a day the child can attend. School-going children should bring the visit forward to a holiday, because enrolment desks process files in token order and waits are common.

A NADRA Juvenile Card, issued to children in the ten-to-eighteen band, strengthens the file as a second identity document but never replaces the B-Form or CRC. Parents of children approaching 18 should note that the Juvenile Card converts to a standard CNIC at adulthood, after which the applicant follows the adult document set on the next renewal. Both documents can be ordered through the PakID app or a NADRA centre before the passport visit.

Fees follow the adult schedule with no child discount. A 36-page, five-year booklet costs Rs 9,000 normally and Rs 15,000 urgently; the 72-page, five-year pair is Rs 16,500 and Rs 27,000; and the ten-year versions cost Rs 13,500/22,500 and Rs 24,750/40,500 in the normal and urgent categories. Validity and page count are chosen by the parents at the counter. Urgent service suits families with imminent travel, while normal service usually suffices for planned holidays.

Payment is cashless through the PSID generated with the online form, and the paid receipt joins the document set at the counter. Processing runs on the same clocks as adult files, 21 working days normally and 5 working days urgently, and progress is visible on 9988 and tracking.dgip.gov.pk. Online renewal of a child's passport is generally impractical, because the presence rule brings the family back to the centre anyway. Parents should keep the child's B-Form with the passport afterwards, because embassies ask for both when issuing child visas.""",
    },
    {
        "doc_id": "PASS-007",
        "category": "passport",
        "title": "Online Passport Renewal in Pakistan: Eligibility Rules on the DGIP Portal",
        "source_url": "https://onlinemrp.dgip.gov.pk/",
        "published_date": "2026-10-15",
        "text": """The Directorate General of Immigration and Passports accepts passport renewals online at onlinemrp.dgip.gov.pk, and the service removes the need for a counter visit for applicants who meet two strict conditions. The first condition is timing: the existing passport must be expiring within 12 months of the renewal request. A passport that has already expired beyond that window, or one with years left on it, falls outside the online route. The portal checks the expiry date against the CNIC record and blocks applications outside the window before any fee is generated.

The second condition is data. The renewal is granted only when no personal data has changed: the name, date of birth, place of birth, and parents' details printed in the old booklet must be exactly what the current record shows. Any correction, however small, sends the applicant to a passport office in person, because data changes are verified against the NADRA record at the counter. Married applicants who changed a surname after marriage must first update the NADRA record, then apply in person.

Eligible applicants follow a short flow. They sign in on the portal, confirm the data carried over from the old passport, select the booklet, 36 or 72 pages and five or ten years, and pick the normal or urgent category. The fee follows the standing schedule, from Rs 9,000 to Rs 40,500 depending on the combination, and is paid cashlessly against the generated PSID. The category should be chosen before payment, because the PSID amount is fixed once generated.

The online route is closed to certain groups regardless of timing. Minors must appear in person with the B-Form or CRC and both parents' CNICs, so a child's renewal stays a counter process. Applicants whose passports were lost, damaged, or issued long ago with different personal particulars also apply at a centre, where the old file can be examined physically. Physical attendance also applies where the old booklet's pages are exhausted but the validity has not ended.

Renewals submitted on or after 15 October 2026 are issued as e-passports, since that date made the electronic booklet the standard for all new issuances. The renewed booklet is an e-passport with an embedded chip, and the data written into it comes from the record confirmed during the online application.

Processing and tracking mirror the counter service: 21 working days for normal files and 5 for urgent, with status available by SMS on 9988 and on tracking.dgip.gov.pk. Applicants who start an online renewal but discover a data mismatch should abandon the attempt and book a centre visit, because a rejected online file wastes the fee cycle and the travel window. The 12-month rule makes planning simple: renewing in the final year of validity keeps every option open, while waiting past expiry narrows the choices.""",
    },
    {
        "doc_id": "PASS-008",
        "category": "passport",
        "title": "Cashless Passport Fee Payment in Pakistan: PSID, 1Bill and QR Channels",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-07-01",
        "text": """Since July 2026 the Directorate General of Immigration and Passports runs a fully cashless fee system: passport offices accept no cash at the counter, and every application fee moves through digital channels tied to a Payment Slip ID (PSID). The change applies to all categories, normal and urgent, for first-time applications, renewals, and minor passports alike. Travellers no longer carry bank drafts or cash envelopes, and the fee for a booklet is fixed at the moment the slip is created.

The PSID is generated at the end of the online application form and carries the exact amount for the chosen combination. The 2026 schedule spans the eight published combinations, from the Rs 9,000 low end to the Rs 40,500 top, with Rs 13,500, Rs 16,500, Rs 22,500, Rs 24,750, Rs 27,000, and Rs 15,000 marking the steps in between. The fee page on the official portal and the Punjab citizen portal publish the same table, so the two figures can be cross-checked before payment.

Payment runs through three cashless routes. The 1Bill invoice attached to the PSID can be paid from any bank's mobile application, internet banking, or an ATM that supports 1Bill. A QR code shown by the portal can be scanned from a banking app. The PSID number can also be paid at bank branches that handle 1Bill invoices over the counter. Payments reflect in the DGIP system shortly after the bank confirms them, so a morning payment is visible by the afternoon visit in most cases.

The paid receipt then becomes part of the document set. Applicants bring the printed or digital payment confirmation to the enrolment visit, where the counter verifies that the PSID has settled before issuing a token. An unpaid or partially paid slip stops the file at the entrance, so the payment should be completed and confirmed in the banking app before leaving home.

The category must be chosen before the PSID is generated, because the slip prints a fixed amount: a normal 36-page, five-year applicant pays Rs 9,000, while an urgent applicant for the same booklet pays Rs 15,000. Selecting the wrong combination means generating a fresh PSID for the correct amount rather than paying the difference at the desk. Urgent files carry the largest premiums: the ten-year, 72-page booklet costs Rs 24,750 normally against Rs 40,500 urgently.

The cashless rule has practical side effects. Queues at fee windows have disappeared, because no money changes hands inside the office; every rupee is traceable through the banking channel used; and applicants abroad or outside the city can pay on behalf of family members by entering the PSID in their own banking app. Online renewals on onlinemrp.dgip.gov.pk use the identical PSID flow. Refund questions, wrong payments, and double payments are handled through the bank first, which is another reason the payment confirmation should be saved.""",
    },
    {
        "doc_id": "PASS-009",
        "category": "passport",
        "title": "Photographs, Biometrics and Common Mistakes in Passport Applications 2026",
        "source_url": "https://dgip.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The e-passport enrolment visit replaces the paper photograph with a live capture. At the desk, the operator photographs the applicant against a plain background, rolls the fingerprints, and records the signature that is written into the chip; the printed photographs that earlier machine-readable passports demanded are no longer part of the file. Applicants should arrive with the face clearly visible and without head coverings other than those worn for religious reasons. Corrective reprints caused by poor photographs or failed prints cost the applicant a repeat visit, so the capture deserves full attention at the desk.

Biometric quality decides how smoothly the booklet clears immigration counters later. Pressed, dry, or scarred fingerprints sometimes fail capture, in which case the operator repeats the roll or records the print as an exception; applicants should not wipe or moisturise their hands in ways that smear the scanner. The signature should be the one habitually used on documents, because banks compare it during verification.

The most common mistake is a data mismatch. The name spelled on the CNIC, the date of birth, and the parents' names must be identical in the online form and the NADRA record; a single transposed letter produces a file the counter must reject for correction. Applicants who changed a name after marriage or through a deed should update NADRA first, then apply for the passport. Children's files inherit the parents' names, so a mismatch there usually traces back to an outdated B-Form.

Category errors are the second family of mistakes. Applicants still ask for the discontinued 100-page booklet, which no longer exists in the e-passport series, or select a page-and-validity combination they did not intend and then dispute the fee. The PSID prints a fixed amount, from Rs 9,000 to Rs 40,500 across the 2026 schedule, so the combination must be settled before payment, and a fresh slip is needed after a wrong selection.

Minor files collect their own mistakes: the B-Form or CRC is missing, one parent's CNIC number is unavailable, or the child does not attend on the visit day. Each gap stops the file, because the counter cannot record both parents' details without their CNICs and cannot enrol a child who is absent. Families should assemble the B-Form, both CNICs, and the paid PSID before taking a token.

Timing assumptions form the last group. Some applicants expect the retired Fast Track service, or believe urgent files return in one day, when the 2026 standard is 21 working days normal and 5 working days urgent. Others skip tracking on 9988 and tracking.dgip.gov.pk, then queue at the centre for information the portal already shows. Booking travel before the booklet is in hand converts every one of these assumptions into a costlier problem.""",
    },

    # ------------------------------- cnic (NADRA) ------------------------------

    {
        "doc_id": "CNIC-001",
        "category": "cnic",
        "title": "NADRA CNIC Fees and Processing Timelines in Pakistan: September 2026 Schedule",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """NADRA's September 2026 fee schedule separates two identity products for citizens living in Pakistan: the Smart National Identity Card, which carries a chip, and the standard CNIC, which is printed. Each product is offered in three service tiers, normal, urgent, and executive, and the tier decides both the fee and the number of days to delivery. Both products are applied for through NADRA registration centres, the PakID mobile application, or the id.nadra.gov.pk web portal, with the same fee schedule everywhere.

The Smart NIC is the premium card. A normal application costs Rs 750 and reaches the applicant in 31 days; the urgent tier costs Rs 1,500 with delivery in 23 days; and the executive tier costs Rs 2,500 with delivery in 9 days. The chip version is the card accepted where biometric verification hardware reads the embedded data. Applicants upgrading from an older printed card to the Smart NIC use the renewal tiers and receive the chip card by courier.

The standard CNIC is cheaper, and a first issuance in the normal tier is free of charge, delivered in 15 days. An applicant who needs the same card faster pays Rs 1,150 for the urgent tier, delivered in 12 days, or Rs 2,150 for the executive tier, delivered in 6 days. The free normal tier makes the first card at 18 the least expensive identity document in the system. The no-fee tier applies to the first standard card only; upgrades to urgent or executive processing for that same first card carry the prices above.

A duplicate of an existing standard CNIC, issued when the card is lost or damaged, costs Rs 400 in the normal tier with 15 days to delivery. The urgent duplicate costs Rs 1,150 in 12 days and the executive duplicate Rs 2,150 in 6 days, matching the urgent and executive prices of a fresh card because the printing work is identical.

Renewal and modification of a standard CNIC sit on a slower clock than duplicates. The normal tier costs Rs 400 with delivery in 31 days, the urgent tier Rs 1,150 in 23 days, and the executive tier Rs 2,150 in 9 days. Modification covers changes such as a corrected name, an updated address, or a refreshed photograph on the existing record. The longer normal window reflects the verification work behind changed fields, which duplicates do not require.

Choosing a tier is a trade between money and waiting. A citizen renewing well before expiry pays Rs 400 and waits 31 days; a citizen whose card expires before a bank deadline pays Rs 2,150 and holds the new card within 9 days. Delivery days are counted from successful submission, and the schedule is published on nadra.gov.pk with the helpline 1777 for confirmation.""",
    },
    {
        "doc_id": "CNIC-002",
        "category": "cnic",
        "title": "Documents Required for CNIC Renewal, Modification and Reprint at NADRA",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """A standard CNIC renewal is the lightest case. The applicant needs the existing CNIC number, a fresh photograph, and updated biometrics; no supporting paperwork is required when every printed field stays the same. The September 2026 fees are Rs 400 for the normal tier with 31 days to delivery, Rs 1,150 for urgent with 23 days, and Rs 2,150 for executive with 9 days. Renewal becomes due when the card reaches its expiry date, when the photograph no longer resembles the holder, or when the chip stops responding.

Modification cases add one document per changed field. A name change after marriage is supported by the NADRA-registered marriage certificate; other name corrections rely on documents that establish the corrected name in the official record. The counters reject modifications where the supporting document spells the name differently from the requested entry, so the certificate should be checked before the visit. Modifications are priced on the renewal clock, not the duplicate clock, because each changed field is re-verified.

An address change requires proof of residence for the new address. Ownership papers of the house, a registered tenancy agreement, or a utility bill in the applicant's or the family's name are the documents the operator checks against the family record. Where the applicant moves within the same family house, the modification records the new present address without touching the permanent family address.

A reprint, requested when the card is lost, stolen, or damaged but no field has changed, needs only the CNIC number and fresh biometrics. It is priced as a duplicate: Rs 400 normal with 15 days to delivery, Rs 1,150 urgent with 12 days, and Rs 2,150 executive with 6 days. A card damaged by bending or water counts as a reprint case only if every printed detail remains correct. Reporting the loss to the mobile operator for SIM protection is handled separately from the NADRA file.

Every route can start in the PakID application or at a registration centre. The app collects the photograph and fingerprints at home, uploads the supporting documents as scans, takes the fee through the built-in payment screen, and posts the finished card by courier. Centre visits remain necessary where the app flags a case for in-person verification, for example when the family record does not match the submitted documents.

Renewal timing should respect the 31-day normal window. A citizen whose card expires next month should either renew now in the normal tier or pay Rs 1,150 for the 23-day urgent tier, rather than discover an expired card at a banking counter. The full document list for each case is displayed inside the PakID flow before payment, and the 1777 helpline answers schedule questions. Applicants abroad should use the NICOP route instead, since the standard CNIC presumes residence in Pakistan.""",
    },
    {
        "doc_id": "CNIC-003",
        "category": "cnic",
        "title": "PakID App: Complete NADRA Services Available on Your Mobile Phone",
        "source_url": "https://id.nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """PakID is NADRA's official mobile application, and by 2026 it carries the complete CNIC service desk on a phone screen. Five core services run inside the app: renewal of an expiring card, modification of printed fields, reprint after loss or damage, the start of a first CNIC application, and cancellation of a card that is no longer in use. The app is the same channel for standard CNICs and Smart NICs. Fees paid through the app match the counter schedule exactly, with no service charge added.

Renewal inside PakID follows a guided flow. The applicant confirms the existing record, captures a fresh photograph with the phone camera, scans the fingerprints onto a plain sheet as the app instructs, selects the service tier from the September 2026 schedule, and pays inside the app. The renewed card is printed at a NADRA facility and delivered by courier to the registered address. The app rejects blurred fingerprint scans and asks for a re-scan, so a well-lit table and clean hands shorten the session.

Modification through the app mirrors the counter requirements: the applicant selects the field to change, uploads the supporting document, such as a marriage certificate for a surname change or a tenancy agreement for an address change, and pays the modification fee of Rs 400 in the normal tier. Cases the system flags for in-person verification receive an appointment at the linked registration centre instead of home delivery.

A first CNIC begins, but does not finish, in PakID. The app records the applicant's details and photograph and issues a case number, after which the 18-year-old completes fingerprints and verification in person at a NADRA centre, because the first card requires physical biometrics. The app shows the documents to carry, the fee due, which is nothing for the normal standard tier, and the centre's queue status.

Cancellation completes the service list. A card reported lost can be cancelled inside the app so it stops working in verification systems, and a replacement duplicate is then requested in the same session. The cancellation record also protects against the cancelled card being used to register SIMs or open accounts. Payment inside the app runs through debit cards and mobile banking, and the receipt appears in the app's history alongside the tracking status of the courier.

NADRA repeatedly warns that it has no authorised agents: no franchise, travel agent, or data entry shop can submit a PakID or CNIC case on someone's behalf. The application should be installed only from the official app stores, and questions go to the 1777 helpline rather than to middlemen. Using the app directly keeps the fee at the published Rs 400 to Rs 2,500 range and keeps personal data out of strangers' hands.""",
    },
    {
        "doc_id": "CNIC-004",
        "category": "cnic",
        "title": "Changing Your CNIC Address in Pakistan: Temporary and Permanent Options",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """A CNIC carries two addresses with different legal weights: the permanent address, which belongs to the family record and usually reflects the ancestral or owned home, and the temporary or present address, which records where the citizen currently lives. The two are stored separately in the NADRA database, and the printed card shows the permanent address while the present address stays in the system record. Tenants, students in hostels, and employees on postings typically keep the family home as the permanent address and register the city of work or study as the present address.

Updating either one is a modification case priced on the September 2026 schedule: Rs 400 normal over 31 days, Rs 1,150 urgent over 23 days, and Rs 2,150 executive over 9 days. Both addresses can be corrected in a single modification, so an applicant who has moved house does not pay twice. The fee is the same for a permanent-only change, a present-only change, or both together.

Proof of residence decides the case. For a present address, the operator accepts a registered tenancy agreement, a utility bill in the applicant's name, or an employer's or educational institution's certificate confirming the current residence. For a permanent address, the documents come from the family side: ownership papers of the property or the family's registered record showing the household at that location.

The modification runs through the PakID application or a registration centre. In the app, the applicant selects the address field, uploads the proof as a scan, takes fresh fingerprints on paper as instructed, and pays inside the app; the counter route performs the same steps in person. Cases where the uploaded proof conflicts with the family record are called in for verification before printing.

An outdated address has concrete costs. Banking and telecom KYC reads the CNIC record, so a mismatch between the card and the actual residence can slow account updates and SIM verification; election lists and property records key off the same data. A driver's licence file and a passport application both inherit the CNIC address, so errors propagate into later documents. Citizens who move should treat the address update as part of the move, alongside the utility transfer.

The delivery days counted for modification, 31 normal, 23 urgent, and 9 executive, begin at successful submission, and the updated card arrives by courier at the address on record. Applicants who need the card urgently for a bank or visa file should choose the executive tier, since Rs 2,150 buys the corrected card within 9 days, roughly a quarter of the normal wait. The helpline 1777 confirms which documents will be accepted for a specific housing situation before the fee is paid.""",
    },
    {
        "doc_id": "CNIC-005",
        "category": "cnic",
        "title": "Lost CNIC in Pakistan: Duplicate Process and SIM Card Safety Steps",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """A lost CNIC is replaced through a duplicate case, not a renewal, because the record itself is unchanged. The September 2026 duplicate fees run Rs 400 for the normal tier over 15 days, Rs 1,150 urgent over 12 days, and Rs 2,150 executive over 6 days. The replacement card carries the same number, the same printed data, and a fresh photograph and biometrics. Duplicate requests do not change the address, the name, or any other field; a change requires the modification route instead.

The duplicate is requested in the PakID application or at a registration centre. In the app, the applicant enters the CNIC number, confirms that the data is unchanged, captures the photograph and fingerprints, and pays the tier fee; the counter route performs the same steps with the help of the operator. The card number surviving the replacement is deliberate: bank accounts, property records, and SIM registrations stay attached to it. The fee is charged per duplicate case, so repeated losses repeat the cost, and the executive tier at Rs 2,150 is the fastest way back to a working card.

The SIM exposure is the urgent part of losing a CNIC. Mobile SIMs are registered against the card number, and a finder or thief can activate connections in the owner's name. The holder should list every SIM issued against the CNIC through the PTA SIM Information System, keep only the numbers actually in use, and ask the operator to block the rest the same day. The check takes minutes and is free, which makes it the first step after the loss is noticed.

Blocking matters because misuse of a registered SIM lands on the registered owner: fraud messages, mobile wallet accounts, and verification codes can all route through a SIM the owner never uses. Operators accept block requests at service centres and through their apps once ownership is confirmed, and the block confirmation should be saved with the duplicate application receipt.

Prevention costs less than recovery. The CNIC number should be stored somewhere separate from the card; photocopies should be handed over only with a purpose, and sensitive copies can be marked with the date and the purpose in writing across the face. A photograph of the card, kept on a personal device, speeds up the re-entry of the number into forms while the duplicate is in production. NADRA's helpline 1777 guides holders through the duplicate request and confirms that no authorised agent is involved in the process.

Two boundary cases are worth knowing. A card found after the duplicate is requested should be surrendered, since two live cards with one number create verification conflicts. And a holder who moves abroad replaces the CNIC with NICOP rather than a duplicate, because the standard card presumes residence in Pakistan; the duplicate route is for citizens living inside the country.""",
    },
    {
        "doc_id": "CNIC-006",
        "category": "cnic",
        "title": "First CNIC at 18: Free Standard Card and In-Person Biometrics Requirement",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """A Pakistani citizen turns 18 and becomes eligible for the first Computerised National Identity Card, and the standard first card in the normal tier is free of charge. NADRA delivers it in 15 days. The no-fee policy covers only this first standard issuance; faster processing on the same first card costs Rs 1,150 for the urgent tier at 12 days, or Rs 2,150 for the executive tier at 6 days. The card remains valid for ten years for most adults, and its renewal then follows the standard renewal tiers.

The first CNIC cannot be completed entirely online. The PakID application can start the case: the applicant enters personal details, links the family record, and captures a photograph. But the fingerprints and the verification interview happen in person at a NADRA registration centre, because a first card must be anchored to physical biometrics that no prior record holds. Applicants who begin in the app receive a case number that the centre counter uses to pull the file without re-entering data.

The documents for the first card come from the family file. The applicant brings the B-Form or Child Registration Certificate issued in childhood, or relies on the parents' registered family record, and carries both parents' CNIC numbers for the verification. Where the parents' marriage or the family record was never updated, the correction is made at the centre before the card is queued for printing. The B-Form remains the cleanest single document, because it already lists the child against both parents.

Timing matters because the card unlocks everything else. A SIM registration, a bank account, a driving licence learner permit, a passport application, and college admissions all demand a CNIC number, and the free normal tier's 15-day window fits most academic calendars. Students with fee deadlines or exam registrations choose the executive tier when the 15-day wait would miss a date.

The centre visit is short but should be planned. Original documents are checked, the photograph is retaken under studio light if the app capture is weak, and the fingerprints of both hands are rolled. The applicant receives a tracking reference, and the card is delivered by courier to the family address recorded in the system. Weekday mornings are the quietest, and the token system at most centres posts the expected wait at the entrance.

NADRA's standing warning applies with special force to first-time applicants, who are the main target of touts around campuses: the organisation has no authorised agents, the normal first card costs nothing, and any shop charging a "processing fee" for the free tier is overcharging for a service NADRA provides free. Questions go to the 1777 helpline or the nadra.gov.pk website.""",
    },
    {
        "doc_id": "CNIC-007",
        "category": "cnic",
        "title": "NICOP Fees 2026: Zone A and Zone B Categories for Overseas Pakistanis",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """The National Identity Card for Overseas Pakistanis, NICOP, is the identity document NADRA issues to citizens living abroad, including dual nationals, and its 2026 fee schedule is organised by zone rather than by service tier alone. Two zones cover the world: Zone A, which contains the United States and Europe, and Zone B, which contains the Middle East and Africa. The zone, not the applicant's nationality, sets the price. The card identifies the holder as a citizen of Pakistan while they live and work outside the country.

Zone A applicants pay in US dollars: USD 39 for the normal category, USD 57 for the urgent category, and USD 75 for the executive category. These amounts apply to fresh NICOP issuance, and the three categories differ in processing speed rather than in the card itself, which carries the same chip and printed data in every tier. Urgent and executive processing compress the waiting period for applicants facing travel or documentation deadlines.

Zone B, covering the Middle East and Africa, is roughly half the Zone A price. A normal NICOP costs USD 20, the urgent category USD 30, and the executive category USD 40. An engineer in Riyadh and a nurse in Lagos therefore pay the Zone B figures, while a software developer in Toronto and a student in London pay the Zone A figures, regardless of which Pakistani city their family record comes from.

The categories buy time. Applicants with a visa appointment or a banking deadline choose the executive category; routine renewals and first cards for children usually travel on the normal category. Because the fee is charged in dollars, applicants should plan the payment through a card or account that handles foreign currency without surprise conversion charges. Children's NICOPs follow the same zone pricing as adults, with no separate child rate.

NICOP earns its fee in practical rights: it proves Pakistani citizenship for holders who carry a foreign passport, supports visa-free entry to Pakistan for its holders, and works for banking, property, and identification transactions inside Pakistan. Overseas citizens who return permanently can transition to a standard CNIC, but for life abroad the NICOP is the recognised document. The distinction matters at borders, where the foreign passport alone does not state the Pakistani citizenship.

Applications and payments run through the PakID application and Pakistani missions abroad, with the September 2026 schedule displayed before payment so the zone and category are confirmed on screen. The 1777 helpline from inside Pakistan, and the mission's consular desk from abroad, resolve zone disputes, for example for applicants in countries not obviously listed under either zone. Renewals of expiring NICOPs use the same zone table, so a Zone B renewal at the normal category costs USD 20.""",
    },
    {
        "doc_id": "CNIC-008",
        "category": "cnic",
        "title": "NICOP Application Guide: Required Documents and Step-by-Step Process",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """A NICOP application is document-driven: NADRA issues the card against proof of Pakistani citizenship and proof of the applicant's life abroad. The core set is short. An applicant who already holds a Pakistani CNIC or an earlier NICOP supplies that number; the foreign passport or the residence permit of the country of stay provides the overseas side of the record. Dual nationals hold the NICOP alongside their foreign passport, using each where it is recognised.

Applicants without any Pakistani identity document rely on the family link instead. The parents' CNIC or NICOP numbers, and where available the applicant's B-Form or Child Registration Certificate from childhood, establish the citizenship side. Names must be spelled consistently across the Pakistani record and the foreign passport; a mismatch is the most common reason a NICOP case is returned for correction. Copies should be scanned in colour, because black-and-white scans of stamps and seals are frequently rejected.

Minors follow the same structure through their parents. The application records both parents' NICOP or CNIC numbers, attaches the child's B-Form or the family registration showing the child, and uses the child's own photograph. Children born abroad to Pakistani parents are eligible, and their NICOP becomes the citizenship document they carry before any Pakistani passport is issued. The child's name on the B-Form must match the name entered in the application letter for letter.

The process runs on two channels. The PakID application accepts the whole flow from abroad: account creation, data entry, document uploads as scans, photograph capture against the app's guidelines, and payment in US dollars at the zone rate, USD 39, 57, or 75 in Zone A and USD 20, 30, or 40 in Zone B. Pakistani missions abroad accept the same applications at their consular counters for applicants who prefer paper.

After submission the case moves through verification against the family record, printing at a NADRA facility in Pakistan, and international courier delivery to the address entered in the application. The PakID application shows the case status at each step, and the delivery address can be the applicant's overseas residence; no visit to Pakistan is required at any point. Delivery timelines are shown at submission and vary by category, which is why applicants with fixed travel dates pick the urgent or executive category.

Practical habits shorten the process. Scanning documents in colour at full page width avoids rejected uploads; the photograph should follow the app's plain-background rules closely enough that no retake is demanded; and the application number should be saved outside the phone in case the app is reinstalled. Consular desks and the 1777 helpline handle the cases that stall in verification.""",
    },
    {
        "doc_id": "CNIC-009",
        "category": "cnic",
        "title": "NADRA Services Overview: CNIC, NICOP, Family Registration and Helpline 1777",
        "source_url": "https://nadra.gov.pk/",
        "published_date": "2026-09-01",
        "text": """The National Database and Registration Authority maintains the identity infrastructure of Pakistan: the civil registry of citizens, the biometric database behind every CNIC, and the documents that prove family relationships. Its counters, its PakID application, and its web portal handle millions of transactions a year, from a child's B-Form to an overseas citizen's NICOP. Understanding which service belongs to which window saves a wasted trip, because the fee schedules, documents, and delivery times differ from one product to the next.

The core citizen services sit on the CNIC line: first issuance at 18 with the standard normal tier free of charge, renewal of expiring cards, modification of printed fields, and duplicates for lost or damaged cards. The September 2026 schedule prices renewals and modifications at Rs 400 normal, Rs 1,150 urgent, and Rs 2,150 executive, with the Smart NIC chip version at Rs 750, Rs 1,500, and Rs 2,500. Delivery days in every tier run from successful submission, and courier delivery is included in the published fee.

Family services surround the card. The B-Form and Child Registration Certificate document a child against the parents' record; the Family Registration Certificate lists a household's members for visa and admission purposes; and the Juvenile Card gives children between ten and eighteen a chip-carrying identity document of their own. Marriage and divorce records flow into the same registry through the union council system. These documents are prerequisites for school admissions, passports for minors, and most inheritance paperwork.

Overseas Pakistanis are served by the NICOP line, priced by zone in US dollars, and by the Pakistan Origin Card for former citizens who have taken another nationality. Both cards are applied for through PakID and the Pakistani missions abroad, and both carry the holder's citizenship status for use at borders, banks, and property registries. NICOP fees follow the Zone A and Zone B table in US dollars, from USD 20 to USD 75 by zone and category.

Access runs through three official channels: registration centres in every district, the PakID mobile application with payment and courier delivery built in, and the nadra.gov.pk web portal. The helpline 1777 answers fee, document, and status questions, and the online complaint system tracks cases that stall in verification. Centres post token queues at the entrance, and the busiest days are the start and end of the month.

One warning repeats across every service: NADRA has no authorised agents. No franchise, estate office, or photo shop can file a case, speed up a queue, or guarantee a card for a fee; every legitimate transaction happens at the counters, in PakID, or on the portal, at the published prices. Applicants who pay middlemen lose the money and leave their biometric data with strangers.""",
    },

    # --------------------- driving licence (Punjab / Sindh) --------------------

    {
        "doc_id": "DL-001",
        "category": "driving_license",
        "title": "Punjab Learner Driving Permit 2026: Rs 500 Fee and Dastak Online Process",
        "source_url": "https://dastak.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """Every new driver in Punjab starts with a learner driving permit, the document that makes supervised practice legal before any test is attempted. In 2026 the permit costs Rs 500 per vehicle category, and one permit is required for each category the applicant intends to learn, whether motorcycle, motor car, or another class listed by the traffic police. The minimum age for a car learner permit is 18 under the Motor Vehicles Ordinance.

The fastest route runs through Dastak, the Punjab government's online service desk at dastak.punjab.gov.pk. The applicant creates an account with the CNIC and a mobile number, selects the learner permit service, uploads the required documents, pays the Rs 500 fee through the integrated payment channel, and receives the permit without standing in a traffic police queue. Payment confirmations appear in the account dashboard, and the uploaded documents are checked by the licensing authority before issuance.

The traditional route remains open at the licensing branch of the local traffic police. The applicant brings the documents in person, takes a token, pays at the counter, and collects the permit; the fee is the same Rs 500 per category on both routes. Applicants who prefer paper files use this route, and the counters post the category list at the entrance. Both routes need the same paperwork, so preparing the document set once serves either choice.

The permit's validity is six months, enough to complete the practice period and take the driving test; some centres issue it for one year. The validity window matters because the mandatory learning period must run inside it, and a permit that expires before the test forces a fresh application and a fresh Rs 500 fee. Practice during the window should cover the manoeuvres the later test examines, not only road familiarity.

Dastak support lives on one number: the helpline 1202 answers questions about account creation, document uploads, payment failures, and permit status. Applicants who lose their Dastak password recover it through the same portal with the registered mobile number, and the permit, once issued, can be downloaded and printed from the account dashboard. Printed permits should stay with the learner during practice, because traffic staff can ask for the permit and the CNIC together.

The learner permit is deliberately cheap and deliberately temporary. It grants the right to practise under the conditions the traffic police set, it starts the mandatory learning clock that Punjab measures in 42 days, and it expires rather than renews, because the permanent licence, not another learner permit, is the goal of the exercise. The Rs 500 fee is charged once per category, so a learner adding a motorcycle category to a car permit pays for each separately.""",
    },
    {
        "doc_id": "DL-002",
        "category": "driving_license",
        "title": "Documents Required for a Punjab Learner Driving Permit: Medical Rules",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The Punjab learner permit application is short, but every document on it has a specific role. The list is: a copy of the Computerised National Identity Card, recent passport-size photographs as specified on the application form, the prescribed medical certificate, and the Rs 500 category fee. Missing any one of the four stops the file at the counter or in the Dastak verification queue. The application itself is filed through dastak.punjab.gov.pk or at the licensing branch, and both accept the same document set.

The CNIC copy does more than prove identity: the learner permit is issued against the CNIC record, and the licence file later inherits the same number. Applicants whose CNIC carries an old address should note that the permit follows the card's data; updating NADRA first avoids a mismatch between the permit and the delivery details. The helpline 1202 answers questions about which documents Dastak will accept in a specific case.

The medical certificate is the document applicants underestimate. It must be issued by a registered medical practitioner or a government hospital on the prescribed fitness form, confirming that the applicant's vision, hearing, and general condition allow safe driving. The form is available at licensing branches and through the Dastak download section, and an ordinary check-up note or a pharmacy receipt does not substitute for it. Eyesight is the standard failure point, so applicants who use glasses should wear them for the examination and carry the prescription.

Photographs follow the application form's specification for size and background, and the same prints serve the later permanent licence file where the centre does not capture a live photo. Dastak applicants scan the medical certificate and photographs and upload them; counter applicants carry the originals plus copies. The Rs 500 fee is paid online in Dastak or at the counter, and the receipt joins the file.

Eligibility sits under the documents. The Motor Vehicles Ordinance sets the minimum age for a car learner permit at 18, and applicants below that age are rejected regardless of paperwork quality. One permit covers one vehicle category; a learner who wants both motorcycle and car categories files two applications and pays the Rs 500 fee for each. Age is proven by the CNIC date of birth, so no separate birth document is needed.

Verification is where sloppy files die. Dastak checks the uploaded scans against the CNIC record, and the licensing branch re-verifies originals at the counter; an illegible medical certificate is the most common cause of a returned application. A clean set clears in the normal processing window, and the permit is issued for a six-month term at most centres, a twelve-month term at some, ready for the learning period to begin.""",
    },
    {
        "doc_id": "DL-003",
        "category": "driving_license",
        "title": "Punjab Permanent Driving Licence Fees 2026: Car, Motorcycle and Courier",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The Punjab permanent driving licence fee is built from three components rather than one lump sum: the driving test fee, the licence fee for the category, and the courier charge that delivers the printed card. Adding them gives the total an applicant pays for a successful, completed licence file in 2026. The amounts are published by the Punjab traffic police and mirrored on the DLIMS and Dastak portals, so the same three figures appear wherever the applicant applies.

For a motor car, the numbers are Rs 150 for the driving test, Rs 1,350 for the licence, and Rs 480 for courier delivery, a total of Rs 1,980 including the test fee. The test fee is paid when the test is booked after the learner period, and the licence and courier amounts complete the file once the test is passed. A car learner moving to the permanent licence therefore plans for the Rs 1,980 total, not just the licence line.

For a motorcycle, the same structure costs far less: Rs 50 for the test, Rs 450 for the licence, and the same Rs 480 courier, a total of Rs 980. The courier charge is identical across categories because the delivery service is the same; the differences between car and motorcycle files sit almost entirely in the test and licence components. Two-wheel riders who already hold a car licence still pay the motorcycle components when adding the category.

Other categories are priced on the same component model, and the DLIMS portal shows the exact figure for each class during the application, from light transport to commercial classes that carry higher licence fees. Applicants should read the on-screen breakdown before payment, because the total shown there is the authoritative figure for that category on that day.

The courier component is worth understanding. The Rs 480 charge buys home delivery of the printed licence card, so a passed applicant does not return to the centre to collect it; the delivery address is taken from the application. Applicants who prefer to collect in person should confirm the option at their licensing branch, since the online flow prices courier delivery by default. The charge is per file, so it appears once in each category's total rather than shared across categories.

Payment runs through the official channels: the DLIMS portal and Dastak for online payment, and the licensing branch counter for in-person files. Receipts for the test fee and the licence fee should be kept until the card arrives, because the courier delivery is traced against the paid file. A failed test does not consume the licence component; the retake follows the test-fee rules instead.""",
    },
    {
        "doc_id": "DL-004",
        "category": "driving_license",
        "title": "The 42-Day Rule: From Learner Permit to Permanent Driving Licence in Punjab",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """Punjab enforces a 42-day minimum between the issuance of a learner driving permit and the driving test for a permanent licence. The rule is not bureaucracy for its own sake: the days are the supervised practice window in which the learner is expected to move from parking-lot handling to real traffic. Sindh applies the same 42-day standard, KP works on roughly 45 days, and Sindh stretches the requirement to 90 days for commercial categories. Traffic police in Punjab publish the rule alongside the permit process on Dastak, so applicants can read it before paying the Rs 500.

The clock starts when the learner permit is issued, not when practice begins, so delay in applying eats into the practice window. The permit runs six months at most centres, one year at some, and the 42 days must fit inside that validity. A learner who lets the permit lapse before the test pays a fresh Rs 500 and restarts the clock. Booking the test for the day after day 42 is the common pattern, and the DLIMS portal checks the elapsed period at booking.

The flow from learner to permanent licence has four stations. First, the learner permit at Rs 500 per category. Second, the 42 days of documented practice. Third, the driving test, booked at the licensing branch or through the DLIMS portal once the learning period is complete. Fourth, the fee settlement and courier delivery of the printed licence. The stations are sequential; skipping the practice window is impossible because the booking system enforces it.

The money at the last station is predictable. A car file totals Rs 1,980, made of the Rs 150 test fee, the Rs 1,350 licence fee, and the Rs 480 courier; a motorcycle file totals Rs 980 with its Rs 50 test and Rs 450 licence. The test fee is due at booking, and the remaining amounts complete the file after a pass.

What the 42 days should contain is defined by the test that ends them. Practice should cover the manoeuvres the examiner grades: controlled starting and stopping, lane discipline, mirror and signal use, reversing, and parking. Learners who spend the window only on straight-road familiarity arrive at the test with the period complete but the skills missing, and the retake costs another two-week wait.

Provincial comparison puts the Punjab rule in context. A Lahore learner and a Karachi learner both wait 42 days for a car licence; a Peshawar learner waits about 45; and a Karachi commercial-vehicle learner waits 90. The uniform Punjab figure makes planning simple: apply for the learner permit, count 42 days on the calendar, book the test, and the permanent licence follows within the six-month permit window for nearly every applicant.""",
    },
    {
        "doc_id": "DL-005",
        "category": "driving_license",
        "title": "The Punjab Driving Test Explained: Manoeuvres, Scoring and Retakes",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The Punjab driving test is a practical examination administered by the traffic police after the 42-day learner period, and it decides whether the permanent licence is issued. The applicant arrives with the learner permit, the original CNIC, and the test booking confirmation, and should bring the vehicle of the category being tested where the centre requires it. Test slots are booked after the learning period is complete, and the booking receipt names the date, the centre, and the category.

The graded content is driving skill under observation. The examiner watches the start: mirror check, signal, and controlled movement. On the course the grades cover lane discipline, speed appropriate to the road, use of mirrors and indicators, response to signs and to the examiner's instructions, and the quality of stopping. The manoeuvre block tests reversing in a straight line and parking the vehicle within the marked space. Examiners score the whole drive, so a single clean parking job does not rescue a drive full of missed signals.

Common failure points are mundane rather than dramatic. Examinees fail for skipping the mirror-and-signal sequence, cutting lanes on the course, stalling through nervous clutch work, mounting the kerb while parking, or ignoring an instruction the examiner repeats. None of these require exotic skill to fix; they require the practice the 42-day window was designed for, which is why candidates who use the window properly pass at the first attempt.

Failure is not final. Under the rule applied since 2024, an examinee who fails can retake the test after roughly two weeks, booking again at the branch or on DLIMS and paying the applicable test fee for the category, Rs 150 for a car and Rs 50 for a motorcycle. The two-week gap is intended as practice time, and candidates who treat it as such clear the retake.

The test must happen inside the learner permit's validity, and after the 42nd day of the permit period. Candidates should reach the centre early, because tests run in token order and late arrivals can lose the slot to the next batch; the centre's notice board lists the documents checked before the vehicle is called. The motorcycle test runs on a smaller course with the same observation pattern, and helmet rules apply from the first metre.

A pass converts the file instantly: the licence fee and courier charges complete the payment, Rs 1,350 plus Rs 480 for a car licence on top of the Rs 150 test already paid, and the printed card travels by courier to the address on the file. The DLIMS portal reflects the pass, and the new licence becomes verifiable at dlims.punjab.gov.pk/verify once issued.""",
    },

    {
        "doc_id": "DL-006",
        "category": "driving_license",
        "title": "Sindh Driving Licence Fees 2026: DLS Branch Charges and Process",
        "source_url": "https://www.brecorder.com/",
        "published_date": "2026-10-08",
        "text": """Sindh issues driving licences through its Driving Licence System branches, and its 2026 fee structure differs from Punjab's in both shape and size. Where Punjab quotes bundled totals, Sindh lists smaller component charges that accumulate across the file: a lower learner fee, separate lamination and verification charges, and courier delivery priced by distance. Karachi's branches process the largest volumes, and the DLS structure applies across the province's licensing centres.

The Sindh learner permit costs Rs 50, Rs 100, or Rs 150 depending on the vehicle category, a fraction of Punjab's flat Rs 500. The learner period is the same 42 days for ordinary categories, stretched to 90 days for commercial vehicle categories, after which the candidate books the driving test at the DLS branch where the file is registered. The learner fee is paid at the branch counter against the CNIC, and the permit is issued the same day where the medical certificate is in order.

Permanent licence fees are quoted by validity. A three-year car licence costs Rs 960 and a five-year car licence costs Rs 1,260, and the applicant chooses the validity at application. Motorcycle and other categories carry their own figures on the DLS board, and the branch issues the printed card after the test is passed. The five-year option suits drivers who renew rarely; the three-year option suits those who expect data changes such as an address move.

The component charges around the card are distinctive. Lamination of the licence costs Rs 250. NADRA verification of the applicant's record costs Rs 65. The medical examination for the file costs Rs 100. Courier delivery of the finished card runs between Rs 38 and Rs 55 depending on the destination, so two applicants in different cities can pay different delivery amounts for the same licence. These components are listed on the fee board at each branch, so the total can be tallied before payment.

The DLS process itself mirrors the standard sequence. The applicant submits the CNIC copy, photographs, and medical certificate at the branch, receives the learner permit, completes the 42-day or 90-day period, passes the driving test, and pays the applicable components. Receipts are issued at each payment, and the card is laminated and dispatched through the courier service to the applicant's recorded address.

The comparison with Punjab is a planning tool rather than a verdict. A Punjab car applicant pays a bundled Rs 1,980 including test and courier; a Sindh car applicant combining the Rs 960 three-year licence with lamination, verification, medical, and courier lands in a comparable band while holding a shorter validity. Applicants in both provinces should quote their own category and validity at the counter, because the published schedules are revised independently.""",
    },
    {
        "doc_id": "DL-007",
        "category": "driving_license",
        "title": "International Driving Permit from Punjab 2026: Fees and One-Year Validity",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """The International Driving Permit, IDP, is the document that lets a Pakistani licence holder drive legally in foreign countries that recognise the 1949 Geneva Convention on Road Traffic. In Punjab the permit is issued through the province's licensing system, and it does not replace the domestic licence: the IDP is a translation-backed companion that works alongside the Pakistani licence held by the traveller. Rental companies abroad commonly refuse a bare Pakistani licence, which is why the permit exists.

The Punjab fee schedule prices the IDP by vehicle category and by year. A car IDP costs Rs 1,350 per year, a rickshaw IDP costs Rs 400 per year, and courier delivery of the booklet adds Rs 480 to either file. The permit is valid for one year from issue, so frequent travellers renew annually rather than holding a long-validity document. Both category fees are published on the Punjab licensing portals alongside the courier charge.

Eligibility rests on holding a valid Punjab permanent licence for the category in question. The application attaches the CNIC, the existing licence, the passport for name and spelling alignment, and the photographs specified by the form. An applicant whose Pakistani licence has expired cannot obtain the IDP until the domestic licence is renewed, because the permit certifies a licence that must itself be live.

Abroad, the IDP works where the destination recognises permits issued under the 1949 convention. Car rental companies, insurance desks, and traffic police in those countries read the permit's translated categories alongside the domestic licence. The permit does not create driving rights in countries outside the convention list, and some destinations require their own local permit regardless of the IDP, so the destination's rules should be checked before departure. The 1949 convention remains the most widely recognised framework, which is why the Pakistani permit follows it.

Practical details decide whether the document is usable on arrival. The name on the IDP must match the passport, because airlines and rental desks compare those two documents first; the categories printed must cover the vehicle actually rented; and the one-year validity must span the whole trip, not just the outbound flight. Travellers should carry the domestic licence as well, since the permit alone is not sufficient. A photocopy set of both documents, kept separately from the originals, speeds up replacement if the wallet is lost abroad.

The renewal cycle follows the calendar. A traveller whose trips cluster in a single year pays one Rs 1,350 car fee; a driver crossing two validity years renews with a fresh fee and courier charge. Because the courier adds Rs 480 and processing takes days, applicants should file the IDP application before tickets are booked, so the booklet is in hand at departure rather than chasing the traveller.""",
    },
    {
        "doc_id": "DL-008",
        "category": "driving_license",
        "title": "Renewing or Replacing a Punjab Driving Licence: Process and Delivery",
        "source_url": "https://dlims.punjab.gov.pk/",
        "published_date": "2026-10-08",
        "text": """A Punjab driving licence is renewed before its expiry through the same channels that issued it: the DLIMS portal, the Dastak application flow, or the licensing branch counter. Renewal keeps the licence number and category set, refreshes the photograph and validity dates, and issues a new card that is delivered by courier against the standard Rs 480 delivery charge. The renewal window opens in the weeks before the printed expiry date, and the portal shows the exact fee once the licence number is entered.

The renewal file is short: the existing licence, the CNIC, the photographs specified by the form, and the fee displayed on the portal for the category and validity chosen. Older applicants should expect a medical fitness requirement on renewal, since fitness certification is part of the licence framework for senior age bands, and the medical certificate follows the same prescribed form used at first issuance. The fee varies by validity period, so the portal figure, not a remembered amount, is the one to pay.

Timing is the practical trap. A licence renewed before expiry keeps the holder continuously licensed, which matters for insurance claims and for employers who verify the card. An expired licence does not vanish from the record, but driving on it is an offence, and the renewal of a lapsed card is processed at the branch where the lapse is regularised before the new card is issued. Rental agreements and insurance policies assume a live licence, and a lapse discovered at claim time is expensive.

A lost or damaged licence takes the duplicate route. The applicant reports the loss, and where a police report is registered for the lost card, attaches the report copy to the file; damaged cards are surrendered at the counter. The duplicate application carries the CNIC, fresh photographs, and the fee displayed on the portal, and the replacement card is produced with the same number and categories as the lost one.

Between application and delivery, the e-licence covers the gap. The DLIMS portal exposes the holder's current licence data, so a driver whose card is lost before a trip can show the digital record where a physical card is demanded informally, and the verification service at dlims.punjab.gov.pk/verify confirms status to third parties such as employers and rental desks. The e-licence carries a verification code that third parties can check against the DLIMS record.

Changes that accompany renewal are handled in the same visit: a category addition runs through the test route for the new class, an address change updates the delivery record, and a name correction follows the NADRA record first, since the licence prints what the CNIC shows. Keeping the renewal receipt until the courier hands over the new card closes the file cleanly.""",
    },
    {
        "doc_id": "DL-009",
        "category": "driving_license",
        "title": "Driving Licence Verification and e-Licence Download on DLIMS Punjab",
        "source_url": "https://dlims.punjab.gov.pk/verify",
        "published_date": "2026-10-08",
        "text": """The Punjab traffic police expose licence data for public verification at dlims.punjab.gov.pk/verify, and the page has become the standard way to confirm that a licence is real, current, and correctly categorised. The service is free, needs no login, and works for any licence issued by the Punjab licensing system, from a learner permit to a commercial category. The page sits inside the DLIMS platform, the same system that books test appointments and tracks licence files.

The query runs on the licence number or the CNIC. The result shows the holder's name, the licence status, the categories held, the issue and expiry dates, and whether any restriction applies to the file. Employers hiring drivers, car rental desks, and insurance officers use the same page, which is why a mismatch between a physical card and the portal record raises immediate questions. The lookup works on a phone browser, so a checkpoint or rental desk can run it on the spot.

The e-licence is the digital counterpart of the card. A holder whose data appears on the portal can download the electronic licence and carry it on a phone; it carries the same categories and validity as the printed card. It serves as a stopgap while a renewal or duplicate card is in courier transit, and many checkpoints accept it, though a physical card remains the safest document to carry on a drive. The download is available to the holder against the licence data, keeping the document out of strangers' hands.

Verification also catches data problems early. A holder who checks the portal after a category addition, an address change, or a renewal sees within days whether the update has landed in the record; corrections are far easier while the file is fresh at the branch than years later at a traffic checkpoint. The learner permit appears on the same record once issued, so learners can confirm their permit before the first practice session.

The DLIMS ecosystem around the verifier includes appointment booking, fee payment records, and the licence application status, all keyed to the CNIC. The Dastak helpline 1202 answers questions the portal cannot resolve, for example a name spelled differently on the card and the portal, and such mismatches are corrected at the issuing branch against the CNIC record. Fee receipts from DLIMS payments appear in the same record, which simplifies disputes about a paid but undelivered card.

For third parties, the verifier is a due-diligence tool with a simple protocol: run the licence number, match the holder's name against the presented card, and note the expiry date. A licence that fails verification, shows categories the card does not display, or expires before the employment or rental period should be rejected, because the portal record, not the plastic, is the authoritative state of the licence.""",
    },

    # ------------------------------- tax (FBR) --------------------------------

    {
        "doc_id": "TAX-001",
        "category": "tax",
        "title": "Tax Year 2026 Return Deadline in Pakistan: 31 October 2026 Extension",
        "source_url": "https://www.fbr.gov.pk/",
        "published_date": "2026-10-15",
        "text": """The deadline for filing the income tax return for tax year 2026 is 31 October 2026, and the date is the product of two extensions layered over the statutory calendar. The Income Tax Ordinance sets the original due date for most individuals and associations of persons at 30 September 2026. FBR first extended the date to 15 October 2026, and then issued Circular 04 of 2026-27 on 15 October 2026, moving the final deadline to 31 October 2026.

The circular is the authoritative document for the date, and it applies to returns for the tax year ended 30 June 2026 filed by individuals and AOPs. Companies whose accounting year ends on 30 June keep a different clock: their return for the same income year is due by 31 December 2026 under the ordinary statutory rule, and the October circular does not shorten that window.

The filing season opened on 1 July 2026, when IRIS began accepting tax year 2026 returns, so taxpayers had four months between the opening and the extended deadline. Filing early avoids the year-end congestion on the portal, leaves time to fix data mismatches against employer and bank records, and starts the clock for inclusion in the Active Taxpayers List. The portal accepts returns with or without payable tax, so a refund-expectation filer gains nothing by waiting.

Missing 31 October 2026 has layered consequences. Section 182 of the Income Tax Ordinance imposes the late-filing penalty, which runs daily and scales with the tax due. The name also drops off the Active Taxpayers List for the following period, which raises withholding rates on banking transactions, property dealings, and vehicle registration until the late return is filed and the list is updated. Employers and banks check the list before applying lower withholding rates, so the cost of a missed deadline follows the taxpayer into the next year.

The extension pattern repeats yearly, which is why the specific circular matters more than the calendar memory. Taxpayers who assume 30 September without checking may file late or, worse, pay estimated taxes against the wrong date; taxpayers who rely on social media rumours of further extensions gamble with section 182 exposure. The safe practice is to treat the latest circular on the FBR website as the operative deadline and to file before it regardless.

For tax year 2026 the operative facts are fixed: filing opened on 1 July 2026, the earlier extension ran to 15 October 2026, and Circular 04 of 2026-27 closed the window at 31 October 2026 for individuals and AOPs, with 31 December 2026 holding for June-year-end companies. Every late day after the operative date feeds the section 182 computation, and the surcharge under section 182A waits behind it for late filers seeking the Active Taxpayers List.""",
    },
    {
        "doc_id": "TAX-002",
        "category": "tax",
        "title": "Documents Salaried Individuals Need for Filing Tax Year 2026 Returns",
        "source_url": "https://iris.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """A salaried individual filing the tax year 2026 return starts from documents the employer has already produced. The salary certificate for the year, or the annual salary slip, states the gross salary, the taxable salary after exemptions, and the tax the employer deducted at source. The employer's annual withholding statement, filed under section 149, mirrors those figures, and the return must agree with them. Where the employer has not issued the certificate, the monthly payslips for the year reconstruct the figures, but the certificate remains the document the portal's salary screen expects.

Bank statements for the salary account cover the same twelve months and substantiate the cash flow the return declares: salary credits, profit on deposits, and any other income routed through the account. Profit on bank deposits is taxable and appears on the statement as withheld amounts, so filers collect the bank's tax certificate for the year rather than estimating from memory.

Tax credit claims each carry their own document. Donations to approved organisations need the donation receipt with the recipient's NTN, because the credit is computed against the recognised amount. Contributions to recognised pension funds carry the fund's annual certificate. Zakat deducted under the Zakat and Ushr Ordinance is evidenced by the zakat certificate the institution issues. Certificates of tax collected on motor vehicle registration and property transactions reduce the final liability where they apply.

The wealth statement, Form 116, is the document set's backbone for filers whose assets moved during the year. It lists assets at year end: immovable property, vehicles, bank balances, investments, and jewellery; liabilities against them; and reconciles the change with the income declared. The statement also records assets acquired during the year with their sources of acquisition, which is the field auditors read first. Salaried filers whose assets are simple still benefit from preparing the statement early, because IRIS requires the reconciliation to balance before the return is submitted.

Filer status should be confirmed before the documents are gathered. An individual already on the Active Taxpayers List files to stay on it; an individual filing for the first time registers on IRIS first, because the return is submitted through the portal's declaration screens. The CNIC, the mobile number registered in the taxpayer's name, and the IRIS password are part of the practical document set, since every screen of the return runs behind that login.

The deadline disciplines the paperwork: tax year 2026 returns close on the extended date of 31 October 2026, and the section 182 penalty for late filing is computed daily after that date. Salaried taxpayers hold the lightest document load of any filer class, but the lightest load still fails an audit when the salary certificate, the bank certificate, and the donation receipts sit in a drawer instead of a folder.""",
    },
    {
        "doc_id": "TAX-003",
        "category": "tax",
        "title": "Filing Tax Year 2026: Documents for Business Individuals and AOPs",
        "source_url": "https://www.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """A business individual, meaning a sole proprietor or a professional in private practice, files the tax year 2026 return against a wider document set than a salaried filer. The core is the record of business activity: books of account in whatever form the business keeps them, sales and purchase invoices, bank statements of the business accounts for the year, and the records of expenses claimed against revenue. Sales tax registration documents, where the business is registered, and the tenancy papers of the shop or office support the activity the return declares.

Withholding obligations add their own papers. A business that withholds tax on payments it makes, salaries, rent, services, or goods, files monthly statements under section 165, and the annual return must reconcile with those filings. Payment vouchers, withholding certificates issued to vendors, and the challans through which the withheld amounts were deposited form the reconciliation trail the portal's withholding screens expect. A business that withheld nothing files the nil position through the same screens, because the absence of statements is itself visible.

An association of persons, AOP, files its own return separate from the returns of its members. The AOP file carries the partnership deed or the constitution, the registration documents of the association, the financial statements for the year, and the computation of each member's share. Members then report their share of the AOP's income in their personal returns, and the two filings must agree.

The wealth statement, Form 116, carries more weight for business filers because business draws and capital movements move personal wealth. The statement lists personal assets and liabilities at year end, records assets acquired during the year, and reconciles the change against income and capital injections. A mismatch between money taken from the business account and wealth appearing in the statement is the classic audit trigger.

Registration papers sit under everything: the NTN issued through IRIS, the registration certificate of the business where one exists, and the prior year's return and wealth statement for continuity. New filers create the IRIS account first at iris.fbr.gov.pk, because the NTN is generated there and every return, statement, and challan reference is keyed to it. The account's registered mobile number receives the verification codes used at every filing, so it should be in the taxpayer's own name.

The calendar is the same as every other filer's: the tax year 2026 return for individuals and AOPs is due by 31 October 2026 under Circular 04 of 2026-27. A late business return compounds the exposure, because section 182's daily penalty runs on the tax due and section 182A's surcharge, Rs 50,000 for an AOP, applies to late filers seeking the Active Taxpayers List. Complete files filed early remain the cheapest strategy in this class.""",
    },
    {
        "doc_id": "TAX-004",
        "category": "tax",
        "title": "Overseas Pakistanis and Tax Year 2026: Residency and Filing Records",
        "source_url": "https://iris.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """Overseas Pakistanis stand on either side of a single line: residency. A citizen whose stay in Pakistan during the tax year meets the statutory residency threshold for individuals is resident and declares worldwide income; a citizen below the threshold is non-resident and declares only Pakistan-source income. The passport's travel history is the document that proves which side of the line the filer stands on.

The identity documents come first: the CNIC or NICOP establishes the Pakistani side, and the foreign passport or residence card anchors the overseas side. NICOP holders who have taken a foreign nationality file with the NICOP number; citizens who retain only the CNIC file with it. The name must be spelled identically on both documents, because IRIS keys the return to the NADRA record. An applicant without either document resolves the record through the family link at NADRA before filing.

Pakistan-source income is documented separately. Rental income needs the tenancy agreements and the bank record of rents received; dividend income appears on the company's dividend statement and the broker's or bank's withholding certificate; profit on bank deposits and Roshan Digital Accounts appears on the bank's annual tax certificate. Each certificate carries the tax already withheld in Pakistan, which the return credits against the assessment.

Residents declaring foreign income add the overseas set: foreign salary slips or business accounts, the foreign tax paid certificates, and, where a double taxation agreement applies, the reference to the treaty article claimed. Foreign tax credit is claimed against the Pakistani assessment on income that was taxed abroad, and the credit cannot exceed the Pakistani tax on that income, so the foreign certificates matter as much as the Pakistani ones. The treaty list is published by FBR, and each agreement names the article governing employment and business income.

The wealth statement, Form 116, applies to overseas filers as well. Assets in Pakistan, property, plots, bank accounts, and investments, are listed with their acquisition sources; liabilities against them are recorded; and remittances sent home during the year explain transfers that would otherwise look like unexplained wealth. Regular remitters should keep the bank's remittance certificates, since the prudential record of remittances also feeds other benefits overseas Pakistanis claim.

The deadlines do not move for residence: the tax year 2026 return falls due on the extended date of 31 October 2026, with IRIS accepting filings from 1 July 2026. A non-resident with no Pakistan-source income often has no return to file at all, while a resident abroad must file from wherever they live; the passport pages decide which description fits, and they should be scanned before the return is started. Filing from abroad also needs a working IRIS password reset path, because locked accounts are harder to fix across time zones.""",
    },
    {
        "doc_id": "TAX-005",
        "category": "tax",
        "title": "FBR IRIS Registration: Getting an NTN for Tax Year 2026 Filing",
        "source_url": "https://iris.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """IRIS is the Federal Board of Revenue's online filing system, and its current generation, IRIS 2.0, runs at iris.fbr.gov.pk. Registration is free and creates the taxpayer's account: the sign-up form asks for the CNIC number, the name exactly as it appears on the CNIC, a mobile number registered in the taxpayer's own name, and an email address for notices. There is no fee at any stage of registration, and no agent is needed to obtain the NTN.

Verification closes the loop. The portal sends a code to the registered mobile and a confirmation link to the email; both must be confirmed before the account activates. On first login the system generates the taxpayer's registration number, the NTN for individuals, which appears on the profile and on every return, statement, and challan the taxpayer files afterwards. Taxpayers who registered in earlier years log in with their existing credentials; IRIS 2.0 migrated the old accounts rather than discarding them.

The NTN is more than a portal credential. Banks ask for it on high-value accounts, property registries attach it to transfer files, and vehicle registration and insurance workflows read it for filer status. A citizen who registers and files the annual return enters the Active Taxpayers List, and the ATL status, not the NTN alone, is what lowers withholding rates at banks and registries. The ATL is updated after filing, and taxpayers check their status on the FBR website before large transactions to confirm the lower rates will apply.

The filing calendar frames the registration decision. IRIS begins accepting tax year 2026 returns on 1 July 2026, and the extended deadline for individuals and AOPs is 31 October 2026 under Circular 04 of 2026-27. A taxpayer registering in October still has time, but a first-time registrant should budget days for verification, profile completion, and the wealth statement rather than hours.

Account hygiene prevents the classic October emergencies. The password should be stored in a password manager rather than a notebook; the registered mobile number should stay with the taxpayer, because SIM recycling into another user's name locks the account out; and the email should be one the taxpayer reads, since notices post there. Password resets run through the portal against the registered contact points. Two-factor prompts at login use the same number, which is why the mobile registration matters more than the email.

Registration is not filing, and the distinction carries money. An NTN without a filed return leaves the taxpayer outside the Active Taxpayers List, exposed to higher withholding; a filed return without the wealth statement where required is incomplete. The complete sequence for tax year 2026 is therefore: register on iris.fbr.gov.pk, confirm the contact points, file the return with Form 116 where applicable, and pay any PSID raised, all before 31 October 2026.""",
    },
    {
        "doc_id": "TAX-006",
        "category": "tax",
        "title": "Section 182 Late-Filing Penalty for Tax Year 2026: Rates and Reductions",
        "source_url": "https://www.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """Section 182 of the Income Tax Ordinance prices lateness. A taxpayer who files the tax year 2026 return after 31 October 2026 owes a penalty computed as the higher of two amounts: 0.1 percent of the tax assessed for each day of default, or Rs 1,000 for each day of default. The daily clock starts the day after the due date and runs until the return is filed. For tax year 2026 the due date is the extended date of 31 October 2026 set by Circular 04 of 2026-27, not the original 30 September.

Two floors and one ceiling shape the computation. The penalty cannot fall below Rs 10,000 for a salaried individual or Rs 50,000 for any other taxpayer, whatever the daily formula produces. It cannot rise above 200 percent of the tax due, which caps runaway cases where the daily amounts would otherwise compound past the tax itself. Both floors are fixed amounts, not percentages, so even a small tax produces at least the floor figure.

A worked example shows the interaction. Take a non-salaried taxpayer with Rs 300,000 of tax due who files 60 days late. The daily comparison is Rs 300 against Rs 1,000, so the Rs 1,000 rate governs and produces Rs 60,000; the minimum of Rs 50,000 is already exceeded, and the 200-percent ceiling of Rs 600,000 is far away. The penalty assessed is Rs 60,000.

The reduction table rewards early correction. A return filed within one month of the due date earns a 75 percent reduction of the penalty; within two months, 50 percent; within three months, 25 percent. In the example above, filing inside the first month would cut the Rs 60,000 to Rs 15,000, and filing inside the second month would cut it to Rs 30,000; after three months the full assessed amount stands.

Salaried taxpayers sit under a lighter floor but the same formula. A salaried individual with Rs 200,000 of tax who files 30 days late compares Rs 200 against Rs 1,000 daily, lands on Rs 30,000 from the daily rate, and stays above the Rs 10,000 salaried floor. The same filer inside the one-month reduction window would see the amount cut by 75 percent to Rs 7,500.

The practical lesson is arithmetic, not folklore. Penalty exposure grows daily, so each week of delay adds Rs 7,000 at the Rs 1,000 rate for a non-salaried filer; the reduction windows close permanently at three months; and the penalty is separate from the section 182A surcharge that late filers pay to re-enter the Active Taxpayers List. Filing on 31 October 2026 costs nothing under this section; filing on 1 November starts the meter.""",
    },
    {
        "doc_id": "TAX-007",
        "category": "tax",
        "title": "Section 182A ATL Surcharge under the Finance Act 2026: Rates and Waiver",
        "source_url": "https://www.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """Section 182A of the Income Tax Ordinance, updated through the Finance Act 2026, adds a second price to late filing: the ATL surcharge. A taxpayer who files the return after the due date and wants the name placed on the Active Taxpayers List pays the surcharge on top of the section 182 penalty. The surcharge is fixed by taxpayer class, not by days of delay. It applies to the tax year 2026 cycle and onward, sitting alongside the penalty regime rather than replacing it.

The Finance Act 2026 rates are Rs 25,000 for an individual, Rs 50,000 for an association of persons, and Rs 100,000 for a company. The amounts do not scale with the tax due or the length of the delay; a salaried individual who files one week late and a businessperson who files five months late face the same Rs 25,000 surcharge when they seek ATL listing. The three amounts were announced with the Finance Act 2026 and are displayed on the FBR's ATL pages.

The surcharge exists to make late filing expensive in a second, predictable way. The section 182 penalty scales with days and tax; the section 182A surcharge does not, so a habitual late filer cannot trade a small tax bill for a small total cost. Together the two provisions make the 31 October 2026 deadline, set for tax year 2026 by Circular 04 of 2026-27, the cheapest date on the calendar.

The Finance Act 2026 carries a targeted relief: Form ATL-U. An individual who owns no property can file ATL-U to seek waiver of the surcharge, so the mechanism is aimed at late filers without real estate rather than at a blanket amnesty. The form is filed through IRIS against the late return, and the waiver decision follows the property record the system holds. Property here means immovable property on the record, so owners of plots and houses alike fall outside the waiver.

Payment runs through the portal. The surcharge is raised as a PSID inside IRIS and paid through the banking channels, and the Active Taxpayers List update follows the filed return and the settled surcharge rather than the payment alone. Companies and AOPs have no ATL-U route in this scheme; their late filers pay the Rs 50,000 and Rs 100,000 amounts respectively to regain listing.

Planning around section 182A is simple arithmetic. Filing by 31 October 2026 costs Rs 0 in surcharge; filing late as an individual costs Rs 25,000 unless the ATL-U waiver succeeds; an AOP pays Rs 50,000; a company pays Rs 100,000. The surcharge is per return cycle, so a taxpayer late in consecutive years faces it again each time. Against those figures, an afternoon with the wealth statement in September is the highest-return tax activity most Pakistani filers can schedule.""",
    },
    {
        "doc_id": "TAX-008",
        "category": "tax",
        "title": "Who Must File a Tax Year 2026 Return in Pakistan",
        "source_url": "https://iris.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """The duty to file a tax year 2026 return falls first on residents whose taxable income for the year exceeds the exemption threshold set by the Finance Act. The threshold differs for salaried and non-salaried individuals, and the Finance Act for each year publishes the slabs; a taxpayer above the applicable slab must file whether or not any tax remains payable after credits. A NTN holder from an earlier year, and a person who filed in the past, remains within the filing net unless the Ordinance exempts them.

Salaried employees above the threshold file even though the employer deducted tax at source under section 149; the deduction does not replace the return, because the Active Taxpayers List is fed by filed returns, not by withholding. Business individuals and professionals in private practice file on their business income, and associations of persons file at the AOP level before the members report their shares.

Companies sit on their own calendar: a company whose accounting year ended on 30 June 2026 files its return by 31 December 2026, while companies with other year-ends follow the window the Ordinance sets for their income year. Companies also file withholding statements where they act as withholding agents, which is a separate obligation from the return itself. A company's filing cycle also feeds the withholding statements for its employees and vendors, so the return season runs year-round for the finance office.

A second group files by choice: taxpayers below the mandatory threshold who want the Active Taxpayers List benefits. ATL listing lowers withholding on cash withdrawals above the regulated limits, property purchases and sales, vehicle registration, and contract rates; for many small traders the withholding saved across a year exceeds the cost of filing a nil or low-tax return. Filing is how they buy the status.

Overseas Pakistanis file when residency or Pakistan-source income pulls them in. A citizen resident under the Ordinance's day-count rules declares worldwide income; a non-resident with rent, dividends, or bank profit in Pakistan files on that income. Property owners abroad who are non-resident but hold Pakistani real estate often file to document the asset trail and claim treaty credits where applicable. NICOP holders file with the NICOP number, and the identity documents should be scanned before the July-to-October window begins.

The consequences of a required return left unfiled stack up: the section 182 penalty runs daily after 31 October 2026, the section 182A surcharge prices re-entry to the Active Taxpayers List at Rs 25,000 for an individual, and the non-filer withholding rates apply at banks and registries in the meantime. The obligation test, above the threshold or holding the income type, should be run every July, when the portal opens for the year's returns.""",
    },
    {
        "doc_id": "TAX-009",
        "category": "tax",
        "title": "Step-by-Step Guide to Filing Your Tax Year 2026 Return on IRIS",
        "source_url": "https://iris.fbr.gov.pk/",
        "published_date": "2026-07-01",
        "text": """Filing the tax year 2026 return on IRIS is a sequence of screens, and knowing the order prevents most October errors. The taxpayer logs in at iris.fbr.gov.pk with the CNIC and password, opens the Declaration menu, and selects the income tax return for tax year 2026, which the portal has offered since 1 July 2026.

The income screens come first. A salaried filer enters the figures from the employer's salary certificate and the section 149 withholding statement; a business filer enters revenue, cost, and expenses from the books; a filer with property or investment income enters each source separately. The portal prefills some employer data from the withholding statements filed under section 149, and prefilled figures should be verified rather than accepted blind. Every entry should match a document in the folder, because the portal's computations are only as accurate as the figures typed into them.

The adjustment and credit screens follow. Donation receipts with recipient NTN feed the donation credit; pension fund certificates feed that credit; zakat certificates enter their deductions; and withholding already suffered, on salary, contracts, vehicles, or property, is entered so the system nets it against the computed tax. Each entry names its section on the screen, and the running computation at the screen's foot shows the effect immediately.

The wealth statement, Form 116, is completed next for filers required to provide it. Assets are listed at year-end values with acquisition sources, liabilities are recorded, and the reconciliation screen must show that the change in net assets is explained by income, inheritances, remittances, or capital gains declared in the return. IRIS will not accept the return while the reconciliation is unbalanced, which is why the statement is built before submission rather than after.

Payment closes the loop where tax is due. The system raises a payment slip, PSID, for the net amount, and the slip is paid through banking channels; the return is submitted once the payment reflects. Payment reflect timelines vary by bank, so a last-day filer pays in the morning rather than the evening. A filer whose computation ends at zero tax submits without a PSID. The acknowledgement of submission appears in the portal, and the filed return's status moves to accepted as verification completes.

The calendar and the verification close the process. The 31 October 2026 deadline under Circular 04 of 2026-27 governs individuals and AOPs; June-year-end companies follow 31 December 2026. After submission the taxpayer confirms the name has entered the Active Taxpayers List, saves the acknowledgement and the computation for the record, and archives the document folder, because the figures typed into this sequence are exactly the figures an audit will request later.""",
    },
]


# ==========================================================================
#  Writers
# ==========================================================================

def _raw_markdown(doc: dict) -> str:
    """Render one document as the body of its data/raw markdown file."""
    return (
        f"# {doc['title']}\n"
        "\n"
        f"- **Doc ID:** {doc['doc_id']}\n"
        f"- **Category:** {doc['category']}\n"
        f"- **Source:** {doc['source_url']}\n"
        f"- **Published:** {doc['published_date']}\n"
        "\n"
        f"{doc['text']}\n"
    )


def write_raw_files() -> dict:
    """Write data/raw/<category>/<doc_id>.md for every document.

    Returns a dict {category: number_of_files_written}.
    """
    counts: Counter = Counter()
    for doc in DOCUMENTS:
        category_dir = RAW_DIR / doc["category"]
        category_dir.mkdir(parents=True, exist_ok=True)
        out_path = category_dir / f"{doc['doc_id']}.md"
        out_path.write_text(_raw_markdown(doc), encoding="utf-8")
        counts[doc["category"]] += 1
    return dict(counts)


def write_corpus_jsonl() -> int:
    """Write data/processed/corpus.jsonl, one JSON object per line.

    Returns the number of records written.
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with CORPUS_JSONL.open("w", encoding="utf-8") as handle:
        for doc in DOCUMENTS:
            record = {
                "doc_id": doc["doc_id"],
                "category": doc["category"],
                "title": doc["title"],
                "source_url": doc["source_url"],
                "published_date": doc["published_date"],
                "word_count": len(doc["text"].split()),
                "text": doc["text"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(DOCUMENTS)


def _metadata_row(doc: dict) -> dict:
    """Build one metadata.csv row, with file_path relative to the project root."""
    raw_path = RAW_DIR / doc["category"] / f"{doc['doc_id']}.md"
    try:
        file_path = raw_path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        file_path = raw_path.as_posix()
    return {
        "doc_id": doc["doc_id"],
        "category": doc["category"],
        "title": doc["title"],
        "source_url": doc["source_url"],
        "published_date": doc["published_date"],
        "file_path": file_path,
        "word_count": len(doc["text"].split()),
    }


def write_metadata_csv() -> int:
    """Write data/metadata.csv with columns doc_id, category, title,
    source_url, published_date, file_path, word_count.

    Returns the number of data rows written.
    """
    METADATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with METADATA_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(METADATA_FIELDS))
        writer.writeheader()
        for doc in DOCUMENTS:
            writer.writerow(_metadata_row(doc))
    return len(DOCUMENTS)


# ==========================================================================
#  Chunk estimate
# ==========================================================================

def estimate_chunks(size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> dict:
    """Estimate the chunk count per document for a sliding word window.

    A document of N words splits into ceil((N - overlap) / (size - overlap))
    chunks once N > size (a single chunk when N <= size). Returns a
    distribution {chunks_per_document: number_of_documents}, sorted by chunk
    count.
    """
    step = size - overlap
    distribution: Counter = Counter()
    for doc in DOCUMENTS:
        n_words = len(doc["text"].split())
        if n_words <= size:
            n_chunks = 1
        else:
            n_chunks = -(-(n_words - overlap) // step)  # ceiling division
        distribution[n_chunks] += 1
    return dict(sorted(distribution.items()))


def estimated_total_chunks(distribution: dict | None = None) -> int:
    """Total chunks across the corpus for the given (or default) distribution."""
    dist = estimate_chunks() if distribution is None else distribution
    return sum(n_chunks * n_docs for n_chunks, n_docs in dist.items())


# ==========================================================================
#  Validation
# ==========================================================================

def validate() -> dict:
    """Enforce every Stage 1 constraint and return a summary dict.

    Prints one "[OK]"/"[FAIL]" line per check. On any failure prints
    "  FAILED", one "   - <error>" line per problem, and raises SystemExit(1).
    """
    errors: list[str] = []

    def check(condition: bool, message: str) -> None:
        if condition:
            print(f"  [OK] {message}")
        else:
            print(f"  [FAIL] {message}")
            errors.append(message)

    total = len(DOCUMENTS)
    check(total == 36, "total document count == 36")

    counts: Counter = Counter(doc["category"] for doc in DOCUMENTS)
    for category in CATEGORIES:
        check(counts.get(category, 0) == 9, f"category '{category}' has exactly 9 documents")

    doc_ids = [doc["doc_id"] for doc in DOCUMENTS]
    check(len(set(doc_ids)) == total, "no duplicate doc_id across all documents")

    word_counts = {doc["doc_id"]: len(doc["text"].split()) for doc in DOCUMENTS}
    out_of_range = {k: v for k, v in word_counts.items() if not MIN_WORDS <= v <= MAX_WORDS}
    check(not out_of_range, f"every text has {MIN_WORDS}-{MAX_WORDS} words")
    for doc_id, wc in sorted(out_of_range.items()):
        errors.append(f"{doc_id} word count {wc} is outside {MIN_WORDS}-{MAX_WORDS}")

    bad_urls = [d["doc_id"] for d in DOCUMENTS if not str(d["source_url"]).startswith("https://")]
    check(not bad_urls, "every source_url starts with https://")
    for doc_id in bad_urls:
        errors.append(f"{doc_id} source_url does not start with https://")

    bad_dates = [d["doc_id"] for d in DOCUMENTS if not str(d.get("published_date", "")).strip()]
    check(not bad_dates, "every published_date is non-empty")
    for doc_id in bad_dates:
        errors.append(f"{doc_id} published_date is empty")

    present = {doc["category"] for doc in DOCUMENTS}
    check(present == set(CATEGORIES), f"all four categories present: {', '.join(CATEGORIES)}")

    if errors:
        print("  FAILED")
        for error in errors:
            print(f"   - {error}")
        raise SystemExit(1)

    total_words = sum(word_counts.values())
    summary = {
        "total": total,
        "counts": {category: counts[category] for category in CATEGORIES},
        "word_counts": {
            "min": min(word_counts.values()),
            "max": max(word_counts.values()),
            "mean": round(total_words / total, 1),
            "total": total_words,
        },
    }
    print(
        "  Word counts: "
        f"min={summary['word_counts']['min']}, "
        f"max={summary['word_counts']['max']}, "
        f"mean={summary['word_counts']['mean']}, "
        f"total={summary['word_counts']['total']}"
    )
    return summary


# ==========================================================================
#  Notebook generator
# ==========================================================================

_CELL_INTRO_MD = """\
# Stage 1 - Data Collection (Track 3)

Notebook for **AskAgent** (CS5004 Advanced Generative AI, Track 3: *Citizen Services Guide*).
It builds and inspects the Stage 1 document corpus that later stages (chunking, FAISS
embedding, LangGraph agents, evaluation) consume.

The corpus holds **36 documents**, 9 in each category:

1. `passport` - e-passport fees, documents, application steps, processing times, tracking, minors, online renewal, cashless payment, biometrics
2. `cnic` - CNIC and NICOP fees, documents, the PakID app, address changes, lost-card duplicates, first CNIC at 18, NADRA services
3. `driving_license` - Punjab learner permits and DLIMS/Dastak flows, permanent licence fees, the 42-day rule, driving tests, Sindh DLS, the International Driving Permit, verification
4. `tax` - FBR tax year 2026 deadlines, filer documents, IRIS registration, sections 182 and 182A, and step-by-step IRIS filing

Every document is a self-contained article of **400-500 words**, enforced by `validate()`.
"""

_CELL_PROJECT_ROOT = """\
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

_CELL_WRITERS = """\
from scripts.stage1_collect_data import (
    write_raw_files,
    write_corpus_jsonl,
    write_metadata_csv,
    validate,
)

raw_counts = write_raw_files()
corpus_records = write_corpus_jsonl()
metadata_rows = write_metadata_csv()
print('Raw files written:', raw_counts)
print('Corpus records written:', corpus_records)
print('Metadata rows written:', metadata_rows)
print('All three Stage 1 writers executed successfully.')
"""

_CELL_VALIDATE = """\
summary = validate()
summary
"""

_CELL_PANDAS = """\
import pandas as pd

df = pd.read_csv('data/metadata.csv')
print(df.groupby('category').size())
print(df['word_count'].describe())
print(df['word_count'].sum())
df.head(10)
"""

_CELL_SAMPLE_DOC = """\
from scripts.stage1_collect_data import DOCUMENTS

doc = DOCUMENTS[0]
for key in ('doc_id', 'category', 'title', 'source_url', 'published_date'):
    print(f'{key}: {doc[key]}')
print('word_count:', len(doc['text'].split()))
print('-' * 72)
print(doc['text'])
"""

_CELL_COUNTS_CHUNKS = """\
import json
from pathlib import Path

from scripts.stage1_collect_data import estimate_chunks

raw_dir = Path('data/raw')
for category in ('passport', 'cnic', 'driving_license', 'tax'):
    n_files = len(list((raw_dir / category).glob('*.md')))
    print(f'{category}: {n_files} raw files')

corpus_path = Path('data/processed/corpus.jsonl')
with corpus_path.open(encoding='utf-8') as handle:
    lines = [line for line in handle if line.strip()]
print('corpus.jsonl records:', len(lines))

first_record = json.loads(lines[0])
print('first record keys:', sorted(first_record.keys()))

distribution = estimate_chunks(size=200, overlap=40)
print('Estimated chunks per document (distribution):', distribution)
print('Estimated total chunks:', sum(n * c for n, c in distribution.items()))
"""

_CELL_CHECKLIST_MD = """\
## Checklist

- [ ] `validate()` printed 10 `[OK]` lines and no `[FAIL]` lines
- [ ] `data/raw/<category>/` holds 9 `.md` files per category, 36 in total
- [ ] `data/processed/corpus.jsonl` holds 36 JSON lines
- [ ] `data/metadata.csv` holds 36 rows plus the header
- [ ] Word counts sit in the 400-500 band with a mean near 450

## Handoff to Stage 2 - Chunking

Stage 2 consumes `corpus.jsonl` with:

- `CHUNK_SIZE_WORDS = 200`
- `CHUNK_OVERLAP_WORDS = 40`

At these settings a 400-500-word document yields **3 chunks** each
(`ceil((words - 40) / 160)`), so the 36-document corpus produces about
**108 chunks** for the FAISS index. Stage 3 wraps retrieval in LangGraph
agents; Stage 4 evaluates answers against this corpus.
"""


def _md_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def _code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def write_notebook() -> Path:
    """Generate notebooks/Stage1_Data_Collection.ipynb (nbformat 4, minor 5)."""
    cells = [
        _md_cell("stage1-intro", _CELL_INTRO_MD),
        _code_cell("stage1-project-root", _CELL_PROJECT_ROOT),
        _code_cell("stage1-writers", _CELL_WRITERS),
        _code_cell("stage1-validate", _CELL_VALIDATE),
        _code_cell("stage1-pandas", _CELL_PANDAS),
        _code_cell("stage1-sample-doc", _CELL_SAMPLE_DOC),
        _code_cell("stage1-counts-chunks", _CELL_COUNTS_CHUNKS),
        _md_cell("stage1-checklist", _CELL_CHECKLIST_MD),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return NOTEBOOK_PATH


# ==========================================================================
#  Orchestrator
# ==========================================================================

def run_all() -> dict:
    """write_raw -> write_corpus -> write_metadata -> validate, then report.

    Returns a summary dict combining the validation summary, the write
    counts, and the chunk estimate.
    """
    raw_counts = write_raw_files()
    corpus_records = write_corpus_jsonl()
    metadata_rows = write_metadata_csv()
    summary = validate()

    distribution = estimate_chunks()
    total_chunks = estimated_total_chunks(distribution)

    print()
    print(
        "Raw files written: "
        f"{sum(raw_counts.values())} "
        f"({', '.join(f'{cat}={n}' for cat, n in raw_counts.items())})"
    )
    print(f"Corpus records written: {corpus_records}")
    print(f"Metadata rows written: {metadata_rows}")
    print(f"Estimated chunks per document (distribution): {distribution}")
    print(f"Estimated total chunks: {total_chunks}")
    print("Confirmation table (documents per category):")
    for category, n in summary["counts"].items():
        print(f"  {category:<16} {n:>2} documents")

    return {
        "validation": summary,
        "raw_files": raw_counts,
        "corpus_records": corpus_records,
        "metadata_rows": metadata_rows,
        "chunk_estimate": {
            "size": CHUNK_SIZE_WORDS,
            "overlap": CHUNK_OVERLAP_WORDS,
            "distribution": distribution,
            "total": total_chunks,
        },
    }


if __name__ == "__main__":
    run_all()
    write_notebook()
    print("Stage 1 complete")
