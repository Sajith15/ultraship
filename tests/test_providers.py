from rateconf.providers import _to_gemini_schema
from rateconf.schema import EXTRACTION_JSON_SCHEMA


def test_gemini_schema_conversion():
    g = _to_gemini_schema(EXTRACTION_JSON_SCHEMA)
    assert g["type"] == "OBJECT"
    # ["string", "null"] becomes STRING + nullable
    assert g["properties"]["load_id"] == {"type": "STRING", "nullable": True}
    origin = g["properties"]["origin"]
    assert origin["type"] == "OBJECT" and origin["nullable"] is True
    assert origin["properties"]["city"] == {"type": "STRING"}
    # gemini's dialect doesn't take additionalProperties
    assert "additionalProperties" not in g
    assert set(g["required"]) == set(EXTRACTION_JSON_SCHEMA["required"])
