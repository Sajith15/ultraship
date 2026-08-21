"""Pipeline orchestration.

raw text -> LLM (structured output) -> JSON parse -> pydantic validation
         -> (on failure: repair prompt with the errors, up to 3 attempts)
         -> post-checks -> confidence score

extract() never raises on bad model output and never returns unvalidated
data. Worst case you get an all-null record at confidence "low" with an
issue list saying why.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from pydantic import ValidationError

from rateconf.prompts import SYSTEM_PROMPT, build_repair_prompt, build_user_prompt
from rateconf.providers import Provider, ProviderError, get_provider
from rateconf.schema import RateConfirmation
from rateconf.validation import Issue, run_checks, score_confidence

logger = logging.getLogger(__name__)

MAX_MODEL_ATTEMPTS = 3


@dataclass
class ExtractionResult:
    record: RateConfirmation
    issues: list[Issue] = field(default_factory=list)
    attempts: int = 0

    @property
    def confidence(self) -> str:
        return self.record.confidence

    def to_output(self) -> dict:
        """The exact JSON object the spec asks for."""
        return self.record.to_output()

    def to_report(self) -> dict:
        """Output plus review metadata (for logging / the review UI)."""
        return {
            "extraction": self.to_output(),
            "issues": [i.to_dict() for i in self.issues],
            "attempts": self.attempts,
        }


def _parse_json_payload(raw: str) -> dict:
    """Parse model output, tolerating prose/markdown around the JSON object."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in model output")
        payload = json.loads(raw[start: end + 1])
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object, got {type(payload).__name__}")
    return payload


def _failure_result(issues: list[Issue], attempts: int) -> ExtractionResult:
    record = RateConfirmation()  # all nulls, confidence defaults to "low"
    return ExtractionResult(record=record, issues=issues, attempts=attempts)


def extract(
    text: str,
    provider: str | Provider = "auto",
    max_attempts: int = MAX_MODEL_ATTEMPTS,
) -> ExtractionResult:
    provider_fn = get_provider(provider) if isinstance(provider, str) else provider

    user_prompt = build_user_prompt(text)
    last_raw = ""
    last_error = ""

    for attempt in range(1, max_attempts + 1):
        try:
            last_raw = provider_fn(SYSTEM_PROMPT, user_prompt)
        except ProviderError as exc:
            logger.error("provider failed on attempt %d: %s", attempt, exc)
            return _failure_result(
                [Issue("provider_failure", "hard", f"LLM call failed: {exc}")], attempt
            )

        try:
            payload = _parse_json_payload(last_raw)
            payload.pop("confidence", None)  # we score this ourselves
            record = RateConfirmation.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)
            logger.warning("attempt %d produced invalid output: %s", attempt, last_error)
            user_prompt = build_repair_prompt(text, last_raw[:4000], last_error[:2000])
            continue

        issues = run_checks(record, text)
        record.confidence = score_confidence(issues)
        return ExtractionResult(record=record, issues=issues, attempts=attempt)

    return _failure_result(
        [Issue(
            "unrecoverable_model_output", "hard",
            f"model output failed validation after {max_attempts} attempts; "
            f"last error: {last_error[:500]}",
        )],
        max_attempts,
    )
