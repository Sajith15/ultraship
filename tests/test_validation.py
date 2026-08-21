from rateconf.schema import Location, RateConfirmation
from rateconf.validation import find_ambiguous_dates, run_checks, score_confidence


def _full_record(**overrides) -> RateConfirmation:
    base = dict(
        load_id="LD1",
        origin=Location(city="Chicago", state="IL", zip="60601"),
        destination=Location(city="New York", state="NY", zip="10012"),
        pickup_date="2026-07-30",
        delivery_date="2026-08-01",
        equipment_type="flatbed",
        line_haul_rate=50.0,
        fuel_surcharge=None,
        total_rate=50.0,
        weight_lbs=182,
        commodity="Ceramics",
    )
    base.update(overrides)
    return RateConfirmation(**base)


SOURCE = "Base Carrier Rate 50.00 USD Total 50.00 USD weight 182"


def test_clean_record_scores_high():
    issues = run_checks(_full_record(), SOURCE)
    assert score_confidence(issues) == "high"


def test_totals_mismatch_is_flagged_for_review():
    rc = _full_record(line_haul_rate=500.0, total_rate=700.0)
    issues = run_checks(rc, "Base Carrier Rate 500.00 Total 700.00")
    codes = {i.code for i in issues}
    assert "totals_mismatch" in codes
    assert score_confidence(issues) == "medium"


def test_totals_with_fuel_that_add_up_pass():
    rc = _full_record(line_haul_rate=500.0, fuel_surcharge=200.0, total_rate=700.0)
    issues = run_checks(rc, "500.00 200.00 700.00")
    assert "totals_mismatch" not in {i.code for i in issues}


def test_missing_critical_field_scores_low():
    rc = _full_record(origin=None)
    issues = run_checks(rc, SOURCE)
    assert score_confidence(issues) == "low"


def test_missing_optional_field_does_not_lower_confidence():
    rc = _full_record(commodity=None, weight_lbs=None)
    issues = run_checks(rc, SOURCE)
    assert score_confidence(issues) == "high"


def test_delivery_before_pickup_scores_low():
    rc = _full_record(pickup_date="2026-08-05", delivery_date="2026-08-01")
    issues = run_checks(rc, SOURCE)
    assert "date_order" in {i.code for i in issues}
    assert score_confidence(issues) == "low"


def test_hallucinated_total_scores_low():
    rc = _full_record(total_rate=9999.0, line_haul_rate=9999.0)
    issues = run_checks(rc, SOURCE)  # 9999 never appears in SOURCE
    assert "ungrounded_total" in {i.code for i in issues}
    assert score_confidence(issues) == "low"


# --- ambiguous date detection -------------------------------------------------

def test_truly_ambiguous_date_detected():
    assert find_ambiguous_dates("Pickup on 3/4/26, rate $500") == ["3/4/26"]


def test_document_convention_disambiguates():
    # 07/30 proves MM/DD (30 > 12), so 08/01 is not ambiguous.
    assert find_ambiguous_dates("ship 07/30/2026 deliver 08/01/2026") == []


def test_conflicting_conventions_flag_everything_ambiguous():
    text = "ship 30/07/2026 deliver 07/30/2026 pay 3/4/26"
    assert "3/4/26" in find_ambiguous_dates(text)


def test_ambiguous_date_lowers_confidence_to_medium():
    rc = _full_record()
    issues = run_checks(rc, SOURCE + " pickup 3/4/26")
    assert "ambiguous_date_format" in {i.code for i in issues}
    assert score_confidence(issues) == "medium"
