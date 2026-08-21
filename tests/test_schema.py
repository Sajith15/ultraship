import pytest
from pydantic import ValidationError

from rateconf.schema import Location, RateConfirmation


def test_equipment_synonyms_map_to_enum():
    assert RateConfirmation(equipment_type="Dry Van").equipment_type == "van"
    assert RateConfirmation(equipment_type="Flatbed").equipment_type == "flatbed"
    assert RateConfirmation(equipment_type="Refrigerated").equipment_type == "reefer"


def test_unknown_equipment_becomes_other_not_crash():
    assert RateConfirmation(equipment_type="step deck").equipment_type == "other"


def test_money_string_coercion():
    rc = RateConfirmation(total_rate="$1,500.00 USD", line_haul_rate="1400.50")
    assert rc.total_rate == 1500.0
    assert rc.line_haul_rate == 1400.5


def test_negative_money_rejected():
    with pytest.raises(ValidationError):
        RateConfirmation(total_rate=-100)


def test_nonsense_weight_degrades_to_null_not_failure():
    # optional field: garbage should become null, not sink the whole record
    # (bad money values on the other hand should fail hard)
    assert RateConfirmation(weight_lbs="g").weight_lbs is None
    assert RateConfirmation(weight_lbs=0).weight_lbs is None
    assert RateConfirmation(weight_lbs=-5).weight_lbs is None
    assert RateConfirmation(weight_lbs="1,500 lbs").weight_lbs == 1500.0


def test_numeric_load_id_and_zip_coerced_to_strings():
    assert RateConfirmation(load_id=64392).load_id == "64392"
    assert Location(city="Chicago", state="IL", zip=60601).zip == "60601"


def test_state_normalized_and_validated():
    assert Location(city="Chicago", state="il").state == "IL"
    with pytest.raises(ValidationError):
        Location(city="Chicago", state="Illinois")


def test_malformed_zip_dropped_not_kept():
    assert Location(city="Chicago", state="IL", zip="ABC123").zip is None
    assert Location(city="Chicago", state="IL", zip="60601-1234").zip == "60601-1234"


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        RateConfirmation(hallucinated_field="boom")


def test_output_shape_matches_spec():
    out = RateConfirmation().to_output()
    assert set(out) == {
        "load_id", "origin", "destination", "pickup_date", "delivery_date",
        "equipment_type", "line_haul_rate", "fuel_surcharge", "total_rate",
        "weight_lbs", "commodity", "confidence",
    }
    assert out["confidence"] == "low"  # safe default
