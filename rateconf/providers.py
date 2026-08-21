"""LLM provider adapters.

A provider is just a callable (system_prompt, user_prompt) -> raw JSON text:
  anthropic - Claude Messages API, schema enforced via forced tool use
  openai    - Chat Completions with strict json_schema mode
  gemini    - generateContent with responseSchema (Gemini's OpenAPI-style
              schema dialect, see _to_gemini_schema)
  mock      - regex extractor, no network or key needed; for tests and the
              offline demo, not a production path

Transient HTTP failures (429/5xx, timeouts) get retried with backoff here.
Semantic failures (bad JSON, schema violations) are extract.py's problem.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable, Optional

import requests

Provider = Callable[[str, str], str]

ANTHROPIC_MODEL = os.environ.get("RATECONF_ANTHROPIC_MODEL", "claude-sonnet-4-5")
OPENAI_MODEL = os.environ.get("RATECONF_OPENAI_MODEL", "gpt-4o-2024-08-06")
GEMINI_MODEL = os.environ.get("RATECONF_GEMINI_MODEL", "gemini-3.7-flash")

_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504}
_MAX_HTTP_RETRIES = 3


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce any output (network, auth, ...)."""


def _post_with_retries(url: str, headers: dict, payload: dict) -> dict:
    last_error: Optional[Exception] = None
    for attempt in range(_MAX_HTTP_RETRIES):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
            if resp.status_code in _TRANSIENT_STATUS:
                last_error = ProviderError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            elif resp.status_code != 200:
                raise ProviderError(f"HTTP {resp.status_code}: {resp.text[:300]}")
            else:
                return resp.json()
        except requests.RequestException as exc:
            last_error = exc
        if attempt < _MAX_HTTP_RETRIES - 1:
            time.sleep(2**attempt)
    raise ProviderError(f"request failed after {_MAX_HTTP_RETRIES} attempts: {last_error}")


def anthropic_provider(system_prompt: str, user_prompt: str) -> str:
    from rateconf.schema import EXTRACTION_JSON_SCHEMA

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise ProviderError("ANTHROPIC_API_KEY is not set")

    data = _post_with_retries(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        payload={
            "model": ANTHROPIC_MODEL,
            "max_tokens": 1500,
            "temperature": 0,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
            # forcing the tool call means Claude has to emit arguments
            # matching input_schema - that's our structured output
            "tools": [
                {
                    "name": "record_extraction",
                    "description": "Record the structured rate confirmation data.",
                    "input_schema": EXTRACTION_JSON_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "record_extraction"},
        },
    )
    for block in data.get("content", []):
        if block.get("type") == "tool_use":
            return json.dumps(block["input"])
    raise ProviderError("Anthropic response contained no tool_use block")


def openai_provider(system_prompt: str, user_prompt: str) -> str:
    from rateconf.schema import EXTRACTION_JSON_SCHEMA

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ProviderError("OPENAI_API_KEY is not set")

    data = _post_with_retries(
        "https://api.openai.com/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "content-type": "application/json"},
        payload={
            "model": OPENAI_MODEL,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "rate_confirmation",
                    "schema": EXTRACTION_JSON_SCHEMA,
                    "strict": True,
                },
            },
        },
    )
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise ProviderError(f"unexpected OpenAI response shape: {exc}")


def _to_gemini_schema(node: dict) -> dict:
    """Convert our JSON schema to Gemini's responseSchema dialect.

    Gemini wants uppercase type names and a `nullable` flag instead of
    `"type": ["string", "null"]`, and doesn't take additionalProperties.
    """
    out: dict = {}
    t = node.get("type")
    if isinstance(t, list):
        non_null = [x for x in t if x != "null"]
        out["type"] = non_null[0].upper()
        if "null" in t:
            out["nullable"] = True
    elif isinstance(t, str):
        out["type"] = t.upper()
    if "description" in node:
        out["description"] = node["description"]
    if "properties" in node:
        out["properties"] = {k: _to_gemini_schema(v) for k, v in node["properties"].items()}
    if "required" in node:
        out["required"] = node["required"]
    return out


def gemini_provider(system_prompt: str, user_prompt: str) -> str:
    from rateconf.schema import EXTRACTION_JSON_SCHEMA

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise ProviderError("GEMINI_API_KEY is not set")

    data = _post_with_retries(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        headers={"x-goog-api-key": api_key, "content-type": "application/json"},
        payload={
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseSchema": _to_gemini_schema(EXTRACTION_JSON_SCHEMA),
            },
        },
    )
    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError) as exc:
        raise ProviderError(f"unexpected Gemini response shape: {exc}")


# ---------------------------------------------------------------------------
# Mock provider. Regexes tuned to the UltraShip TMS rate-con layout so the
# whole pipeline can run offline.
# ---------------------------------------------------------------------------

_STOP_HEADER_RE = re.compile(r"(?m)^\d+ (Pickup|Drop)\s*$")
_ADDRESS_RE = re.compile(
    r"([A-Za-z .'-]+),\s*([A-Z]{2})(?:\s+(\d{5}(?:-\d{4})?))?,\s*USA"
)
_COMMODITY_ROW_RE = re.compile(
    r"Commodity Weight Quantity 1 ([A-Za-z_][\w]*) (\d+(?:\.\d+)?|-)"
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _mmddyyyy_to_iso(value: str) -> Optional[str]:
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", value)
    if not m:
        return None
    return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"


def _parse_stop(block: str, kind: str) -> dict:
    norm = _norm(block)
    stop: dict = {"kind": kind, "location": None, "date": None}
    addr = _ADDRESS_RE.search(norm)
    if addr:
        stop["location"] = {
            "city": addr.group(1).strip(),
            "state": addr.group(2),
            "zip": addr.group(3),
        }
    label = "Delivery Date & Time" if kind == "Drop" else "Shipping Date & Time"
    date_m = re.search(re.escape(label) + r" (\d{1,2}/\d{1,2}/\d{4})", norm)
    if date_m:
        stop["date"] = _mmddyyyy_to_iso(date_m.group(1))
    return stop


def mock_provider(system_prompt: str, user_prompt: str) -> str:
    """Heuristic extraction, same raw-JSON contract as the real providers.

    Exists so the pipeline, validation, and confidence logic can be tested
    end-to-end without an API key.
    """
    doc_m = re.search(r"<document>\n(.*)\n</document>", user_prompt, re.DOTALL)
    text = doc_m.group(1) if doc_m else user_prompt
    norm = _norm(text)

    stops = []
    headers = list(_STOP_HEADER_RE.finditer(text))
    for i, h in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        stops.append(_parse_stop(text[h.start(): end], h.group(1)))

    pickups = [s for s in stops if s["kind"] == "Pickup"]
    drops = [s for s in stops if s["kind"] == "Drop"]
    origin_stop = pickups[0] if pickups else None
    dest_stop = drops[-1] if drops else None

    load_id_m = re.search(r"Reference ID (\S+)", norm)
    equip_m = re.search(r"\b(flatbed|flat bed|reefer|refrigerated|dry van|van)\b", norm, re.I)
    line_haul_m = re.search(r"Base Carrier Rate ([\d,]+(?:\.\d+)?)", norm)
    fuel_m = re.search(r"Fuel Surcharge ([\d,]+(?:\.\d+)?)", norm)
    total_m = re.search(r"\bTotal ([\d,]+(?:\.\d+)?) USD", norm)
    commodity_m = _COMMODITY_ROW_RE.search(norm)

    weight = None
    commodity = None
    if commodity_m:
        commodity = commodity_m.group(1)
        if commodity_m.group(2) != "-":
            weight = float(commodity_m.group(2))

    result = {
        "load_id": load_id_m.group(1) if load_id_m else None,
        "origin": origin_stop["location"] if origin_stop else None,
        "destination": dest_stop["location"] if dest_stop else None,
        "pickup_date": origin_stop["date"] if origin_stop else None,
        "delivery_date": dest_stop["date"] if dest_stop else None,
        "equipment_type": equip_m.group(1).lower() if equip_m else None,
        "line_haul_rate": float(line_haul_m.group(1).replace(",", "")) if line_haul_m else None,
        "fuel_surcharge": float(fuel_m.group(1).replace(",", "")) if fuel_m else None,
        "total_rate": float(total_m.group(1).replace(",", "")) if total_m else None,
        "weight_lbs": weight,
        "commodity": commodity,
    }
    return json.dumps(result)


_PROVIDERS: dict[str, Provider] = {
    "anthropic": anthropic_provider,
    "openai": openai_provider,
    "gemini": gemini_provider,
    "mock": mock_provider,
}


def get_provider(name: str = "auto") -> Provider:
    if name == "auto":
        if os.environ.get("ANTHROPIC_API_KEY"):
            name = "anthropic"
        elif os.environ.get("OPENAI_API_KEY"):
            name = "openai"
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            name = "gemini"
        else:
            raise ProviderError(
                "No API key found. Set ANTHROPIC_API_KEY, OPENAI_API_KEY, or "
                "GEMINI_API_KEY, or pass --provider mock for the offline demo."
            )
    try:
        return _PROVIDERS[name]
    except KeyError:
        raise ProviderError(f"unknown provider '{name}' (choose from {sorted(_PROVIDERS)})")
