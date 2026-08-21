"""Convert the Part 2 / Part 3 markdown write-ups to .docx.

One-off utility for producing submittable Word documents; needs python-docx
(pip install python-docx). Handles only the constructs those files actually
use: #/## headings, wrapped paragraphs, fenced code blocks, "- " bullets,
"1. " numbered items, and inline `code` spans.

Usage: python tools/md_to_docx.py docs/PART2_EVALUATION.md docs/PART2_EVALUATION.docx
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.shared import Pt

CODE_FONT = "Consolas"


def _add_runs(paragraph, text: str) -> None:
    """Add text to a paragraph, rendering `code` spans in a monospace font."""
    for part in re.split(r"(`[^`]+`)", text):
        if part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            run.font.name = CODE_FONT
        elif part:
            paragraph.add_run(part)


def convert(md_path: Path, docx_path: Path) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("# "):
            doc.add_heading(line[2:], level=0)
            i += 1
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=1)
            i += 1
        elif line.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1  # closing fence
            para = doc.add_paragraph()
            run = para.add_run("\n".join(block))
            run.font.name = CODE_FONT
            run.font.size = Pt(8)
        elif line.startswith("- "):
            item = [line[2:]]
            i += 1
            # hard-wrapped continuation lines are indented two spaces
            while i < len(lines) and lines[i].startswith("  "):
                item.append(lines[i].strip())
                i += 1
            _add_runs(doc.add_paragraph(style="List Bullet"), " ".join(item))
        elif re.match(r"^\d+\. ", line):
            item = [re.sub(r"^\d+\. ", "", line)]
            i += 1
            while i < len(lines) and lines[i].startswith("   "):
                item.append(lines[i].strip())
                i += 1
            _add_runs(doc.add_paragraph(style="List Number"), " ".join(item))
        elif not line.strip():
            i += 1
        else:
            para_lines = [line]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not re.match(r"^(#|- |```|\d+\. )", lines[i])
            ):
                para_lines.append(lines[i].strip())
                i += 1
            _add_runs(doc.add_paragraph(), " ".join(para_lines))
    doc.save(docx_path)
    print(f"wrote {docx_path}")


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
