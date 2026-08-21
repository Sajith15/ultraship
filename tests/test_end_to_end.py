"""End-to-end runs over the provided sample rate confirmations (mock provider)."""

from pathlib import Path

import pytest

from rateconf.extract import extract

SAMPLES = Path(__file__).parent.parent / "samples"


def _run(name: str):
    return extract((SAMPLES / name).read_text(encoding="utf-8"), provider="mock")


def test_sample_1_clean_single_stop():
    result = _run("sample_1.txt")
    out = result.to_output()
    assert out["load_id"] == "LD64392"
    assert out["origin"] == {"city": "Chicago", "state": "IL", "zip": "60601"}
    assert out["destination"] == {"city": "New York", "state": "NY", "zip": "10012"}
    assert out["pickup_date"] == "2026-07-30"
    assert out["delivery_date"] == "2026-08-01"
    assert out["equipment_type"] == "flatbed"
    assert out["line_haul_rate"] == 50.0
    assert out["total_rate"] == 50.0
    assert out["weight_lbs"] == 182.0
    assert out["commodity"] == "Ceramics"
    assert out["confidence"] == "high"


def test_sample_2_multistop_with_unmodeled_accessorial():
    result = _run("sample_2.txt")
    out = result.to_output()
    assert out["load_id"] == "LD64408"
    # origin = first pickup (Miami), destination = final drop (San Jose)
    assert out["origin"]["city"] == "Miami" and out["origin"]["state"] == "FL"
    assert out["origin"]["zip"] is None
    assert out["destination"]["city"] == "San Jose" and out["destination"]["state"] == "CA"
    assert out["pickup_date"] == "2026-07-28"
    assert out["delivery_date"] == "2026-08-05"
    # 500 base + 200 carrier charge = 700; fuel is null, so 500 + 0 != 700
    assert out["line_haul_rate"] == 500.0
    assert out["total_rate"] == 700.0
    assert out["weight_lbs"] is None  # weights are "-" in the document
    codes = {i.code for i in result.issues}
    assert "totals_mismatch" in codes
    assert out["confidence"] == "medium"  # flag for human review, don't auto-book


def test_sample_3_clean_single_stop():
    result = _run("sample_3.txt")
    out = result.to_output()
    assert out["load_id"] == "LD64407"
    assert out["pickup_date"] == "2026-07-31"
    assert out["delivery_date"] == "2026-08-02"
    assert out["total_rate"] == 50.0
    assert out["weight_lbs"] == 422.0
    assert out["confidence"] == "high"


@pytest.mark.parametrize("name", ["sample_1.txt", "sample_2.txt", "sample_3.txt"])
def test_all_samples_produce_spec_shaped_json(name):
    out = _run(name).to_output()
    assert out["confidence"] in ("high", "medium", "low")
    for loc_key in ("origin", "destination"):
        assert set(out[loc_key]) == {"city", "state", "zip"}
