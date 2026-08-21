"""Pydantic models the LLM output is validated against.

Anything that doesn't conform raises a ValidationError, which extract.py
turns into a repair prompt instead of crashing or letting bad data through.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, field_validator

EquipmentType = Literal["van", "reefer", "flatbed", "other"]
Confidence = Literal["high", "medium", "low"]

# common equipment names -> our enum; anything we don't recognize goes to
# "other" rather than failing the extraction
_EQUIPMENT_SYNONYMS = {
    "van": "van",
    "dry van": "van",
    "dryvan": "van",
    "53' van": "van",
    "reefer": "reefer",
    "refrigerated": "reefer",
    "reefer van": "reefer",
    "flatbed": "flatbed",
    "flat bed": "flatbed",
    "fb": "flatbed",
}

_ZIP_RE = re.compile(r"^\d{5}(-\d{4})?$")
_MONEY_STRIP_RE = re.compile(r"[$,\s]|usd", re.IGNORECASE)


def _coerce_money(v: object) -> object:
    """Accept '$1,500.00 USD' style strings; reject negatives."""
    if isinstance(v, str):
        cleaned = _MONEY_STRIP_RE.sub("", v)
        if cleaned in ("", "-"):
            return None
        v = float(cleaned)  # raises ValueError -> ValidationError if garbage
    if isinstance(v, (int, float)) and v < 0:
        raise ValueError("money amounts must be non-negative")
    return v


class Location(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str
    state: str
    zip: Optional[str] = None

    @field_validator("city")
    @classmethod
    def _city(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("city must be non-empty")
        return v

    @field_validator("state")
    @classmethod
    def _state(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"[A-Z]{2}", v):
            raise ValueError("state must be a 2-letter USPS code")
        return v

    @field_validator("zip", mode="before")
    @classmethod
    def _zip(cls, v: object) -> Optional[str]:
        if v is None:
            return None
        v = str(v).strip()  # models sometimes send zips as numbers
        # zip is optional, so a malformed one just gets dropped
        return v if _ZIP_RE.fullmatch(v) else None


class RateConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_id: Optional[str] = None
    origin: Optional[Location] = None
    destination: Optional[Location] = None
    pickup_date: Optional[date] = None
    delivery_date: Optional[date] = None
    equipment_type: Optional[EquipmentType] = None
    line_haul_rate: Optional[float] = None
    fuel_surcharge: Optional[float] = None
    total_rate: Optional[float] = None
    weight_lbs: Optional[float] = None
    commodity: Optional[str] = None
    # filled in by validation.py, never by the model; defaults to low so a
    # scoring bug can only make us under-trust, not over-trust
    confidence: Confidence = "low"

    @field_validator("load_id", "commodity", mode="before")
    @classmethod
    def _clean_str(cls, v: object) -> object:
        if v is None:
            return None
        if isinstance(v, int):  # "load_id": 64392 happens
            v = str(v)
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v  # anything else fails type validation and hits the repair loop

    @field_validator("equipment_type", mode="before")
    @classmethod
    def _equipment(cls, v: object) -> object:
        if v is None:
            return None
        if isinstance(v, str):
            key = v.strip().lower()
            if not key or key == "-":
                return None
            return _EQUIPMENT_SYNONYMS.get(key, key if key in ("van", "reefer", "flatbed", "other") else "other")
        return v

    @field_validator("line_haul_rate", "fuel_surcharge", "total_rate", mode="before")
    @classmethod
    def _money(cls, v: object) -> object:
        return _coerce_money(v)

    @field_validator("weight_lbs", mode="before")
    @classmethod
    def _weight(cls, v: object) -> object:
        if isinstance(v, str):
            cleaned = v.replace(",", "").replace("lbs", "").replace("lb", "").strip()
            if cleaned in ("", "-"):
                return None
            try:
                v = float(cleaned)
            except ValueError:
                return None  # "g", "N/A" etc -> weight unknown
        # weight is optional, so garbage becomes null (it still shows up in
        # the issue log as missing) instead of sinking the whole record
        if isinstance(v, (int, float)) and v <= 0:
            return None
        return v

    def to_output(self) -> dict:
        """Serialize to the exact JSON shape required by the spec."""
        return self.model_dump(mode="json")


# JSON Schema handed to the LLM APIs for structured output. No confidence
# field here on purpose - we compute that ourselves in validation.py.
LOCATION_JSON_SCHEMA = {
    "type": ["object", "null"],
    "properties": {
        "city": {"type": "string"},
        "state": {"type": "string", "description": "2-letter USPS state code"},
        "zip": {"type": ["string", "null"]},
    },
    "required": ["city", "state", "zip"],
    "additionalProperties": False,
}

EXTRACTION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "load_id": {"type": ["string", "null"]},
        "origin": LOCATION_JSON_SCHEMA,
        "destination": LOCATION_JSON_SCHEMA,
        "pickup_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "delivery_date": {"type": ["string", "null"], "description": "YYYY-MM-DD"},
        "equipment_type": {
            "type": ["string", "null"],
            "description": "One of: van, reefer, flatbed, other",
        },
        "line_haul_rate": {"type": ["number", "null"]},
        "fuel_surcharge": {"type": ["number", "null"]},
        "total_rate": {"type": ["number", "null"]},
        "weight_lbs": {"type": ["number", "null"]},
        "commodity": {"type": ["string", "null"]},
    },
    "required": [
        "load_id", "origin", "destination", "pickup_date", "delivery_date",
        "equipment_type", "line_haul_rate", "fuel_surcharge", "total_rate",
        "weight_lbs", "commodity",
    ],
    "additionalProperties": False,
}
