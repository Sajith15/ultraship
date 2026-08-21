"""Post-extraction checks and confidence scoring.

Each check emits an Issue with a severity:
  hard - can't trust the record (missing booking-critical data, or the data
         contradicts itself) -> "low", manual review
  soft - usable but a human should glance at it -> "medium", prefill + confirm
  info - expected gaps in optional fields; logged but doesn't move confidence

Confidence is just a function of these checks. The model is never asked for
it (it would say "high").
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Literal, Optional

from rateconf.schema import Confidence, RateConfirmation

Severity = Literal["hard", "soft", "info"]

MONEY_TOLERANCE = 0.01  # a rounding penny is fine, anything more is a conflict
MAX_LEGAL_WEIGHT_LBS = 80_000  # heavier than a max-gross US truckload = suspicious


@dataclass
class Issue:
    code: str
    severity: Severity
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")


def find_ambiguous_dates(source_text: str) -> list[str]:
    """Return slash dates whose day/month order can't be determined.

    Trick: infer the document's convention from its own dates. If any slash
    date has a first component > 12 the doc writes DD/MM; second component
    > 12 means MM/DD. A date like 3/4/26 is only ambiguous when the document
    gives no such evidence, or gives conflicting evidence.
    """
    matches = _SLASH_DATE_RE.findall(source_text)
    if not matches:
        return []
    evidence_mmdd = any(int(b) > 12 for _, b, _ in matches)
    evidence_ddmm = any(int(a) > 12 for a, _, _ in matches)
    convention_known = evidence_mmdd != evidence_ddmm  # exactly one style proven
    if convention_known:
        return []
    return [f"{a}/{b}/{c}" for a, b, c in matches if int(a) <= 12 and int(b) <= 12]


def _grounded(amount: Optional[float], source_text: str) -> bool:
    """Cheap hallucination check: the number has to literally appear in the doc."""
    if amount is None:
        return True
    variants = {
        f"{amount:.2f}", f"{amount:g}", f"{amount:,.2f}",
        f"{int(amount)}" if float(amount).is_integer() else f"{amount:.2f}",
    }
    return any(v in source_text for v in variants)


def run_checks(rc: RateConfirmation, source_text: str) -> list[Issue]:
    issues: list[Issue] = []

    # --- missing fields -----------------------------------------------------
    hard_required = {"origin": rc.origin, "destination": rc.destination, "total_rate": rc.total_rate}
    for name, value in hard_required.items():
        if value is None:
            issues.append(Issue("missing_critical_field", "hard",
                                f"'{name}' is missing; cannot book a load without it"))
    if rc.pickup_date is None:
        issues.append(Issue("missing_pickup_date", "soft", "pickup_date is missing"))
    for name, value in {
        "load_id": rc.load_id, "delivery_date": rc.delivery_date,
        "equipment_type": rc.equipment_type, "line_haul_rate": rc.line_haul_rate,
        "fuel_surcharge": rc.fuel_surcharge, "weight_lbs": rc.weight_lbs,
        "commodity": rc.commodity,
    }.items():
        if value is None:
            issues.append(Issue("missing_optional_field", "info", f"'{name}' is missing"))

    # --- conflicting totals -------------------------------------------------
    if rc.line_haul_rate is not None and rc.total_rate is not None:
        expected = rc.line_haul_rate + (rc.fuel_surcharge or 0.0)
        if abs(expected - rc.total_rate) > MONEY_TOLERANCE:
            issues.append(Issue(
                "totals_mismatch", "soft",
                f"line_haul ({rc.line_haul_rate}) + fuel ({rc.fuel_surcharge or 0}) "
                f"= {expected}, but total_rate is {rc.total_rate}. Probably an "
                f"accessorial charge we don't model; confirm the payable total.",
            ))

    # --- money grounding ----------------------------------------------------
    if not _grounded(rc.total_rate, source_text):
        issues.append(Issue("ungrounded_total", "hard",
                            f"total_rate {rc.total_rate} does not appear in the document text"))
    if not _grounded(rc.line_haul_rate, source_text):
        issues.append(Issue("ungrounded_line_haul", "soft",
                            f"line_haul_rate {rc.line_haul_rate} does not appear in the document text"))

    # --- dates ----------------------------------------------------------------
    if rc.pickup_date and rc.delivery_date and rc.delivery_date < rc.pickup_date:
        issues.append(Issue("date_order", "hard",
                            f"delivery_date {rc.delivery_date} is before pickup_date {rc.pickup_date}"))
    ambiguous = find_ambiguous_dates(source_text)
    if ambiguous and (rc.pickup_date or rc.delivery_date):
        issues.append(Issue(
            "ambiguous_date_format", "soft",
            f"document contains slash dates whose day/month order is unprovable: "
            f"{', '.join(sorted(set(ambiguous)))}",
        ))

    # --- weight sanity --------------------------------------------------------
    if rc.weight_lbs is not None and rc.weight_lbs > MAX_LEGAL_WEIGHT_LBS:
        issues.append(Issue("implausible_weight", "soft",
                            f"weight_lbs {rc.weight_lbs} exceeds max legal gross weight"))

    return issues


def score_confidence(issues: list[Issue]) -> Confidence:
    severities = {i.severity for i in issues}
    if "hard" in severities:
        return "low"
    if "soft" in severities:
        return "medium"
    return "high"
