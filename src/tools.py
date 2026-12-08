"""
Deterministic fee and date tools for AskAgent (Track 3: Citizen Services Guide).

Two public tools, matching the project brief:
  1. fee_calculator(...)              passport, CNIC, NICOP, driving licence, IDP fees
  2. processing_date_calculator(...)  add working days to a start date

Every fee value is taken from the corpus documents (PASS-001, CNIC-001,
CNIC-007, DL-001, DL-003, DL-006, DL-007), so tool answers stay consistent
with the RAG answers. Tools are pure Python, network-free, and deterministic,
so Stage 5's tool agent can call them safely.

Self-test: python scripts/stage3_tools.py
"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ===========================================================================
#  Fee data tables (all values verified against the corpus)
# ===========================================================================

PASSPORT_FEES: dict[tuple[int, int], dict[str, int]] = {
    (36, 5):  {"normal": 9_000,  "urgent": 15_000},
    (36, 10): {"normal": 13_500, "urgent": 22_500},
    (72, 5):  {"normal": 16_500, "urgent": 27_000},
    (72, 10): {"normal": 24_750, "urgent": 40_500},
}

CNIC_SMART_NIC_FEES: dict[str, int] = {"normal": 750, "urgent": 1_500, "executive": 2_500}
CNIC_STANDARD_FEES: dict[str, dict[str, int]] = {
    "first":        {"normal": 0,    "urgent": 1_150, "executive": 2_150},
    "renewal":      {"normal": 400,  "urgent": 1_150, "executive": 2_150},
    "modification": {"normal": 400,  "urgent": 1_150, "executive": 2_150},
    "duplicate":    {"normal": 400,  "urgent": 1_150, "executive": 2_150},
}

NICOP_FEES: dict[str, dict[str, int]] = {
    "zone_a": {"normal": 39, "urgent": 57, "executive": 75},
    "zone_b": {"normal": 20, "urgent": 30, "executive": 40},
}

# Punjab: test_fee (once) + licence_per_year * years + courier (once)
PUNJAB_DL: dict[str, dict[str, int | None]] = {
    "car":        {"test": 150, "licence_per_year": 1_350, "courier": 480},
    "motorcycle": {"test": 50,  "licence_per_year": 450,   "courier": 480},
    "rickshaw":   {"test": None, "licence_per_year": 400,  "courier": 480},
    "ltv":        {"test": None, "licence_per_year": 1_850, "courier": 480},
    "htv":        {"test": None, "licence_per_year": 1_850, "courier": 480},
    "psv":        {"test": None, "licence_per_year": 1_850, "courier": 480},
    "tractor":    {"test": None, "licence_per_year": 950,  "courier": 480},
}
PUNJAB_LEARNER_FEE = 500  # per category, paid online via Dastak

SINDH_DL: dict[tuple[str, str], int] = {
    ("learner",       "motorcycle"):     50,
    ("learner",       "car"):           100,
    ("learner",       "car+motorcycle"):150,
    ("permanent_3yr", "motorcycle"):    510,
    ("permanent_3yr", "car"):           960,
    ("permanent_3yr", "car+motorcycle"):1_410,
    ("permanent_5yr", "motorcycle"):    660,
    ("permanent_5yr", "car"):         1_260,
    ("permanent_5yr", "car+motorcycle"):1_860,
}
SINDH_EXTRAS: dict[str, int] = {
    "lamination": 250,
    "nadra_verification": 65,
    "medical_examination": 100,
    "courier_karachi": 38,   # 55 outside Karachi per DL-006
}

IDP_PUNJAB: dict[str, dict[str, int]] = {
    "car":      {"per_year": 1_350, "courier": 480},
    "rickshaw": {"per_year": 400,   "courier": 480},
}

PROCESSING_DAYS: dict[str, dict[str, int]] = {
    "passport":                    {"normal": 21, "urgent": 5},
    "cnic_smart_nic":              {"normal": 31, "urgent": 23, "executive": 9},
    "cnic_standard_first":         {"normal": 15, "urgent": 12, "executive": 6},
    "cnic_standard_renewal":       {"normal": 31, "urgent": 23, "executive": 9},
    "cnic_standard_modification":  {"normal": 31, "urgent": 23, "executive": 9},
    "cnic_standard_duplicate":     {"normal": 15, "urgent": 12, "executive": 6},
    "idp":                         {"normal": 5},
}

# Pakistan fixed Gregorian public holidays for 2026. Islamic holidays are
# moon-dependent and are not included by default; Stage 5 can pass them
# explicitly via the `holidays` argument.
PAKISTAN_HOLIDAYS_2026: list[str] = [
    "2026-02-05",  # Kashmir Solidarity Day
    "2026-03-23",  # Pakistan Day
    "2026-05-01",  # Labour Day
    "2026-08-14",  # Independence Day
    "2026-09-06",  # Defence Day
    "2026-11-09",  # Iqbal Day
    "2026-12-25",  # Quaid-e-Azam Day
]

VEHICLE_ALIASES: dict[str, str] = {
    "car": "car", "jeep": "car", "motor car": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "bike": "motorcycle",
    "rickshaw": "rickshaw",
    "car+motorcycle": "car+motorcycle",
    "car and motorcycle": "car+motorcycle",
    "both": "car+motorcycle",
    "ltv": "ltv", "htv": "htv", "psv": "psv", "tractor": "tractor",
}


# ===========================================================================
#  Helpers
# ===========================================================================

def _normalize(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).strip().lower()


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _error(service: str, message: str) -> dict:
    return {"ok": False, "tool": "fee_calculator", "service": service, "error": message}


# ===========================================================================
#  Sub-calculators
# ===========================================================================

def _passport_fee(pages=None, validity_years=None, processing=None) -> dict:
    if pages is None and validity_years is None and processing is None:
        rows = [
            {"pages": p, "validity_years": v, "processing": m, "fee_pkr": a}
            for (p, v), modes in PASSPORT_FEES.items()
            for m, a in modes.items()
        ]
        return {
            "ok": True, "tool": "fee_calculator", "service": "passport",
            "type": "price_list", "currency": "PKR", "options": rows,
            "notes": "Fee depends on pages (36 or 72), validity (5 or 10 years), "
                     "and processing (normal or urgent). Fast Track is not available.",
            "source": "PASS-001",
        }

    p = _to_int(pages)
    v = _to_int(validity_years)
    m = _normalize(processing)
    if p is None or v is None or m is None:
        return _error("passport", "Please specify pages (36 or 72), "
                                  "validity_years (5 or 10), and processing (normal or urgent).")
    if (p, v) not in PASSPORT_FEES:
        return _error("passport",
                      f"No passport with {p} pages and {v}-year validity. "
                      f"Valid combinations: {sorted(PASSPORT_FEES.keys())}.")
    if m not in PASSPORT_FEES[(p, v)]:
        return _error("passport", f"Unknown processing {m!r}. Valid: normal, urgent.")

    amount = PASSPORT_FEES[(p, v)][m]
    return {
        "ok": True, "tool": "fee_calculator", "service": "passport",
        "parameters": {"pages": p, "validity_years": v, "processing": m},
        "total": amount, "currency": "PKR",
        "breakdown": [{"item": f"e-passport {p}-page {v}-year {m}", "amount": amount}],
        "notes": "Paid cashlessly (PSID or 1Bill). Fast Track is not available for e-passports.",
        "source": "PASS-001",
    }


def _cnic_fee(card_type=None, service_type=None, speed=None) -> dict:
    ct = _normalize(card_type)
    st = _normalize(service_type) or "renewal"
    sp = _normalize(speed) or "normal"

    if ct is None:
        options = []
        for name, price in CNIC_SMART_NIC_FEES.items():
            options.append({"card_type": "smart_nic", "service_type": "any",
                            "speed": name, "fee_pkr": price})
        for st_name, tiers in CNIC_STANDARD_FEES.items():
            for name, price in tiers.items():
                options.append({"card_type": "standard_cnic", "service_type": st_name,
                                "speed": name, "fee_pkr": price})
        return {
            "ok": True, "tool": "fee_calculator", "service": "cnic",
            "type": "price_list", "currency": "PKR", "options": options,
            "notes": "Smart NIC is priced per speed. Standard CNIC is priced by service_type "
                     "(first, renewal, modification, duplicate). First standard CNIC in the "
                     "normal tier is free.",
            "source": "CNIC-001",
        }

    if ct == "smart_nic":
        if sp not in CNIC_SMART_NIC_FEES:
            return _error("cnic", f"Unknown speed {sp!r}. Valid: normal, urgent, executive.")
        amount = CNIC_SMART_NIC_FEES[sp]
        return {
            "ok": True, "tool": "fee_calculator", "service": "cnic",
            "parameters": {"card_type": "smart_nic", "service_type": st, "speed": sp},
            "total": amount, "currency": "PKR",
            "breakdown": [{"item": f"Smart NIC ({st}, {sp})", "amount": amount}],
            "notes": "Same fee for new, renewal, modification, or duplicate Smart NIC.",
            "source": "CNIC-001",
        }

    if ct in ("standard_cnic", "standard"):
        if st not in CNIC_STANDARD_FEES:
            return _error("cnic", f"Unknown service_type {st!r}. Valid: "
                                   "first, renewal, modification, duplicate.")
        if sp not in CNIC_STANDARD_FEES[st]:
            return _error("cnic", f"Unknown speed {sp!r} for standard {st}. "
                                   "Valid: normal, urgent, executive.")
        amount = CNIC_STANDARD_FEES[st][sp]
        note = "First standard CNIC in normal tier is free." if (st == "first" and sp == "normal") else \
               "Paid via PakID app or NADRA centre."
        return {
            "ok": True, "tool": "fee_calculator", "service": "cnic",
            "parameters": {"card_type": "standard_cnic", "service_type": st, "speed": sp},
            "total": amount, "currency": "PKR",
            "breakdown": [{"item": f"Standard CNIC ({st}, {sp})", "amount": amount}],
            "notes": note, "source": "CNIC-001",
        }

    return _error("cnic", f"Unknown card_type {ct!r}. Valid: smart_nic, standard_cnic.")


def _nicop_fee(zone=None, speed=None) -> dict:
    z = _normalize(zone)
    sp = _normalize(speed) or "normal"
    if z is None:
        rows = [{"zone": zk, "speed": spk, "fee_usd": amt}
                for zk, tiers in NICOP_FEES.items() for spk, amt in tiers.items()]
        return {
            "ok": True, "tool": "fee_calculator", "service": "nicop",
            "type": "price_list", "currency": "USD", "options": rows,
            "notes": "Zone A covers USA, Canada, UK, Europe, Australia, NZ, Japan. "
                     "Zone B covers Middle East, Africa, and other countries.",
            "source": "CNIC-007",
        }
    if z not in NICOP_FEES:
        return _error("nicop", f"Unknown zone {z!r}. Valid: zone_a, zone_b.")
    if sp not in NICOP_FEES[z]:
        return _error("nicop", f"Unknown speed {sp!r}. Valid: normal, urgent, executive.")
    amount = NICOP_FEES[z][sp]
    return {
        "ok": True, "tool": "fee_calculator", "service": "nicop",
        "parameters": {"zone": z, "speed": sp},
        "total": amount, "currency": "USD",
        "breakdown": [{"item": f"Smart NICOP ({z}, {sp})", "amount": amount}],
        "notes": "Charged in PKR after USD conversion.",
        "source": "CNIC-007",
    }


def _driving_license_fee(province=None, vehicle=None, validity_years=1,
                         licence_type="permanent", include_extras=True) -> dict:
    prov = _normalize(province)
    veh = VEHICLE_ALIASES.get(_normalize(vehicle) or "", _normalize(vehicle))
    lt = _normalize(licence_type) or "permanent"
    years = _to_int(validity_years) or 1

    if prov is None:
        return _error("driving_license",
                      "Please specify province ('punjab' or 'sindh').")
    if veh is None:
        return _error("driving_license",
                      f"Please specify vehicle. Valid: {sorted(set(VEHICLE_ALIASES.values()))}.")

    # Punjab
    if prov == "punjab":
        if lt == "learner":
            return {
                "ok": True, "tool": "fee_calculator", "service": "driving_license",
                "parameters": {"province": "punjab", "vehicle": veh, "licence_type": "learner"},
                "total": PUNJAB_LEARNER_FEE, "currency": "PKR",
                "breakdown": [{"item": "Punjab learner permit (per category)",
                               "amount": PUNJAB_LEARNER_FEE}],
                "notes": "Paid via Dastak (dastak.punjab.gov.pk) or at a licensing branch. "
                         "Valid for 6-12 months depending on centre.",
                "source": "DL-001",
            }
        if veh not in PUNJAB_DL:
            return _error("driving_license",
                          f"Punjab does not list vehicle {veh!r}. "
                          f"Valid: {sorted(PUNJAB_DL.keys())}.")
        if not 1 <= years <= 5:
            return _error("driving_license",
                          f"Punjab validity_years must be 1-5, got {years}.")
        info = PUNJAB_DL[veh]
        items: list[dict] = []
        total = 0
        if info["test"] is not None:
            items.append({"item": "Driving test fee", "amount": info["test"]})
            total += info["test"]
        licence_fee = info["licence_per_year"] * years
        items.append({"item": f"Licence fee ({years} year{'s' if years > 1 else ''})",
                      "amount": licence_fee})
        total += licence_fee
        if include_extras:
            items.append({"item": "Courier charge", "amount": info["courier"]})
            total += info["courier"]
        return {
            "ok": True, "tool": "fee_calculator", "service": "driving_license",
            "parameters": {"province": "punjab", "vehicle": veh, "licence_type": "permanent",
                           "validity_years": years},
            "total": total, "currency": "PKR",
            "breakdown": items,
            "notes": "Test fee is paid once; each extra year adds the yearly licence fee. "
                     "Courier is charged once.",
            "source": "DL-003",
        }

    # Sindh
    if prov == "sindh":
        if lt == "learner":
            key = ("learner", veh)
        else:
            key = (("permanent_5yr" if years == 5 else "permanent_3yr"), veh)
        if key not in SINDH_DL:
            return _error("driving_license",
                          f"Sindh does not list {lt} for {veh!r}. "
                          f"Valid combinations: {sorted(SINDH_DL.keys())}.")
        base = SINDH_DL[key]
        items = [{"item": f"Sindh {lt} fee ({veh})", "amount": base}]
        total = base
        if include_extras and lt != "learner":
            for name, amount in SINDH_EXTRAS.items():
                items.append({"item": name.replace("_", " ").title(), "amount": amount})
                total += amount
        return {
            "ok": True, "tool": "fee_calculator", "service": "driving_license",
            "parameters": {"province": "sindh", "vehicle": veh, "licence_type": lt,
                           "validity_years": 3 if lt != "learner" and years != 5 else years},
            "total": total, "currency": "PKR",
            "breakdown": items,
            "notes": "Sindh permanent fees include lamination, NADRA verification, medical, "
                     "and TCS courier (Rs 38 in Karachi, Rs 55 elsewhere).",
            "source": "DL-006",
        }

    return _error("driving_license", f"Unknown province {prov!r}. Valid: punjab, sindh.")


def _idp_fee(vehicle=None, years=1, include_courier=True) -> dict:
    veh = VEHICLE_ALIASES.get(_normalize(vehicle) or "", _normalize(vehicle))
    yrs = _to_int(years) or 1
    if veh not in IDP_PUNJAB:
        return _error("idp", f"Unknown IDP vehicle {veh!r}. Valid: car, rickshaw.")
    if not 1 <= yrs <= 3:
        return _error("idp", f"IDP years must be 1-3, got {yrs}.")
    info = IDP_PUNJAB[veh]
    items = [{"item": f"IDP {veh} ({yrs} year{'s' if yrs > 1 else ''})",
              "amount": info["per_year"] * yrs}]
    total = info["per_year"] * yrs
    if include_courier:
        items.append({"item": "Courier charge", "amount": info["courier"]})
        total += info["courier"]
    return {
        "ok": True, "tool": "fee_calculator", "service": "idp",
        "parameters": {"vehicle": veh, "years": yrs},
        "total": total, "currency": "PKR",
        "breakdown": items,
        "notes": "IDP requires a valid Pakistani licence. Valid in countries recognising "
                 "the 1949 Geneva Convention.",
        "source": "DL-007",
    }


# ===========================================================================
#  Public tool 1: fee_calculator
# ===========================================================================

def fee_calculator(service: str, **params) -> dict:
    """Compute a specific fee or return the full price list for a service.

    service: "passport" | "cnic" | "nicop" | "driving_license" | "idp"
    params : service-specific keyword arguments (see sub-calculators).
    """
    svc = _normalize(service)
    if svc in ("passport", "epassport", "e-passport"):
        return _passport_fee(**params)
    if svc in ("cnic", "nic", "smart_nic", "smart nic"):
        return _cnic_fee(**params)
    if svc == "nicop":
        return _nicop_fee(**params)
    if svc in ("driving_license", "driving licence", "driving license", "dl", "licence"):
        return _driving_license_fee(**params)
    if svc in ("idp", "international driving permit"):
        return _idp_fee(**params)
    return _error(svc or "unknown",
                  f"Unknown service {service!r}. "
                  "Valid: passport, cnic, nicop, driving_license, idp.")


# ===========================================================================
#  Public tool 2: processing_date_calculator
# ===========================================================================

def _parse_date(s: Any) -> date | None:
    if isinstance(s, date) and not isinstance(s, datetime):
        return s
    if isinstance(s, datetime):
        return s.date()
    if not s:
        return None
    try:
        return datetime.strptime(str(s).strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


def _add_working_days(start: date, n: int, holidays: set[date] | None = None) -> tuple[date, int, list[date]]:
    """Add `n` working days to `start`, skipping Sat/Sun and any holidays.

    Returns (completion, weekends_skipped, holidays_actually_skipped)."""
    holidays = holidays or set()
    current = start
    added = 0
    weekends = 0
    hols_hit: list[date] = []
    while added < n:
        current += timedelta(days=1)
        if current.weekday() >= 5:  # Sat=5, Sun=6
            weekends += 1
            continue
        if current in holidays:
            hols_hit.append(current)
            continue
        added += 1
    return current, weekends, hols_hit


def _lookup_processing_days(service: str, mode: str, subtype: str | None = None) -> int | None:
    svc = _normalize(service)
    md = _normalize(mode)
    if svc == "passport":
        return PROCESSING_DAYS["passport"].get(md)
    if svc == "cnic":
        key = f"cnic_{_normalize(subtype) or 'smart_nic'}"
        return PROCESSING_DAYS.get(key, {}).get(md)
    if svc == "idp":
        return PROCESSING_DAYS["idp"].get(md)
    return None


def processing_date_calculator(
    start_date,
    working_days=None,
    service=None,
    processing_mode=None,
    subtype=None,
    include_weekends: bool = False,
    holidays: list[str] | None = None,
) -> dict:
    """Add `working_days` (or the lookup for service+mode) to `start_date`.

    If `working_days` is None, it is looked up from PROCESSING_DAYS using
    `service` (+ optional `subtype`) and `processing_mode`. Weekends and
    holidays are skipped when `include_weekends=False`; when True, N calendar
    days are added instead.
    """
    sd = _parse_date(start_date)
    if sd is None:
        return {"ok": False, "tool": "processing_date_calculator",
                "error": f"Invalid start_date {start_date!r}. Use YYYY-MM-DD."}

    if working_days is None:
        if service is None or processing_mode is None:
            return {"ok": False, "tool": "processing_date_calculator",
                    "error": "Provide working_days, or service + processing_mode."}
        working_days = _lookup_processing_days(service, processing_mode, subtype)
        if working_days is None:
            return {"ok": False, "tool": "processing_date_calculator",
                    "error": f"No processing days for service={service!r}, "
                             f"processing_mode={processing_mode!r}, subtype={subtype!r}."}

    n = _to_int(working_days)
    if n is None:
        return {"ok": False, "tool": "processing_date_calculator",
                "error": f"Invalid working_days {working_days!r}."}
    if n < 0:
        return {"ok": False, "tool": "processing_date_calculator",
                "error": f"working_days must be >= 0, got {n}."}
    if n == 0:
        return {"ok": True, "tool": "processing_date_calculator",
                "start_date": sd.isoformat(), "working_days": 0,
                "include_weekends": include_weekends,
                "completion_date": sd.isoformat(),
                "calendar_days_elapsed": 0, "weekends_skipped": 0,
                "holidays_skipped": [],
                "notes": "Zero working days; completion date equals start date."}

    holiday_set: set[date] = set()
    for h in holidays or []:
        d = _parse_date(h)
        if d:
            holiday_set.add(d)

    if include_weekends:
        completion = sd + timedelta(days=n)
        return {
            "ok": True, "tool": "processing_date_calculator",
            "start_date": sd.isoformat(), "working_days": n,
            "include_weekends": True,
            "completion_date": completion.isoformat(),
            "calendar_days_elapsed": n, "weekends_skipped": 0,
            "holidays_skipped": [],
            "notes": "Calendar days counted (weekends are not skipped).",
        }

    completion, weekends, hols_hit = _add_working_days(sd, n, holiday_set)
    return {
        "ok": True, "tool": "processing_date_calculator",
        "start_date": sd.isoformat(), "working_days": n,
        "include_weekends": False,
        "completion_date": completion.isoformat(),
        "calendar_days_elapsed": (completion - sd).days,
        "weekends_skipped": weekends,
        "holidays_skipped": [d.isoformat() for d in hols_hit],
        "notes": f"{n} working days from {sd.isoformat()} = {completion.isoformat()}.",
    }


# ===========================================================================
#  Catalogue for the LLM tool schema (used by Stage 5)
# ===========================================================================

def tool_catalog() -> list[dict]:
    """Return the two tools' descriptions in a schema-friendly form."""
    return [
        {
            "name": "fee_calculator",
            "description": "Compute a Pakistani citizen-service fee. "
                           "Returns a specific total when parameters are given, "
                           "or the full price list when service-specific args are missing.",
            "services": {
                "passport": ["pages (36|72)", "validity_years (5|10)",
                             "processing (normal|urgent)"],
                "cnic": ["card_type (smart_nic|standard_cnic)",
                         "service_type (first|renewal|modification|duplicate)",
                         "speed (normal|urgent|executive)"],
                "nicop": ["zone (zone_a|zone_b)",
                          "speed (normal|urgent|executive)"],
                "driving_license": ["province (punjab|sindh)",
                                    "vehicle (car|motorcycle|rickshaw|ltv|htv|psv|tractor|car+motorcycle)",
                                    "validity_years (1-5 punjab, 3 or 5 sindh)",
                                    "licence_type (learner|permanent)"],
                "idp": ["vehicle (car|rickshaw)", "years (1-3)"],
            },
        },
        {
            "name": "processing_date_calculator",
            "description": "Add N working days (skipping weekends and optional holidays) "
                           "to a YYYY-MM-DD start date. If working_days is omitted, "
                           "the standard processing time is looked up from service + "
                           "processing_mode.",
            "parameters": ["start_date (YYYY-MM-DD)", "working_days (int, optional)",
                           "service (passport|cnic|idp, optional)",
                           "processing_mode (normal|urgent|executive, optional)",
                           "subtype (smart_nic|standard_first|standard_renewal|"
                           "standard_modification|standard_duplicate, optional)",
                           "include_weekends (bool)",
                           "holidays (list of YYYY-MM-DD strings, optional)"],
        },
    ]