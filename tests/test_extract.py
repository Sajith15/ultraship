"""Pipeline behavior under model misbehavior, using fake providers."""

import json

from rateconf.extract import extract
from rateconf.providers import ProviderError

VALID_PAYLOAD = {
    "load_id": "LD1",
    "origin": {"city": "Chicago", "state": "IL", "zip": "60601"},
    "destination": {"city": "New York", "state": "NY", "zip": "10012"},
    "pickup_date": "2026-07-30",
    "delivery_date": "2026-08-01",
    "equipment_type": "flatbed",
    "line_haul_rate": 50.0,
    "fuel_surcharge": None,
    "total_rate": 50.0,
    "weight_lbs": 182,
    "commodity": "Ceramics",
}
SOURCE = "Base Carrier Rate 50.00 Total 50.00 weight 182 07/30/2026 08/01/2026"


def test_happy_path():
    result = extract(SOURCE, provider=lambda s, u: json.dumps(VALID_PAYLOAD))
    assert result.confidence == "high"
    assert result.record.load_id == "LD1"
    assert result.attempts == 1


def test_garbage_then_valid_recovers_via_repair_loop():
    calls = []

    def flaky(system, user):
        calls.append(user)
        if len(calls) == 1:
            return "Sure! Here is the extraction you asked for: not json at all"
        return json.dumps(VALID_PAYLOAD)

    result = extract(SOURCE, provider=flaky)
    assert result.attempts == 2
    assert result.confidence == "high"
    # the second call should be a repair prompt carrying the error back
    assert "could not be parsed" in calls[1]


def test_json_wrapped_in_prose_is_tolerated():
    raw = "Here you go:\n```json\n" + json.dumps(VALID_PAYLOAD) + "\n```"
    result = extract(SOURCE, provider=lambda s, u: raw)
    assert result.record.load_id == "LD1"


def test_persistent_garbage_never_crashes_returns_low_confidence_nulls():
    result = extract(SOURCE, provider=lambda s, u: "{{{ definitely broken")
    assert result.confidence == "low"
    assert result.record.total_rate is None
    assert {i.code for i in result.issues} == {"unrecoverable_model_output"}


def test_schema_violation_triggers_repair():
    bad = dict(VALID_PAYLOAD, total_rate=-50)  # negative money is rejected
    seen = []

    def provider(system, user):
        seen.append(user)
        return json.dumps(bad if len(seen) == 1 else VALID_PAYLOAD)

    result = extract(SOURCE, provider=provider)
    assert result.attempts == 2
    assert result.record.total_rate == 50.0


def test_model_supplied_confidence_is_ignored():
    payload = dict(VALID_PAYLOAD, confidence="high", total_rate=9999.0, line_haul_rate=9999.0)
    result = extract(SOURCE, provider=lambda s, u: json.dumps(payload))
    # 9999 is not grounded in the source -> low, regardless of the model's claim
    assert result.confidence == "low"


def test_provider_outage_degrades_gracefully():
    def down(system, user):
        raise ProviderError("connection refused")

    result = extract(SOURCE, provider=down)
    assert result.confidence == "low"
    assert result.issues[0].code == "provider_failure"
