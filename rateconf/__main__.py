"""CLI entry point.

Usage:
    python -m rateconf samples/sample_1.txt
    python -m rateconf samples/sample_1.txt --provider mock --report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from rateconf.extract import extract


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="rateconf", description="Extract structured data from a rate confirmation."
    )
    parser.add_argument("file", type=Path, help="path to the rate confirmation raw text")
    parser.add_argument(
        "--provider",
        default="auto",
        choices=["auto", "anthropic", "openai", "gemini", "mock"],
        help="LLM provider (auto = pick based on available API keys)",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="include validation issues and attempt count in the output",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    try:
        text = args.file.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot read {args.file}: {exc}", file=sys.stderr)
        return 2

    result = extract(text, provider=args.provider)
    payload = result.to_report() if args.report else result.to_output()
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
