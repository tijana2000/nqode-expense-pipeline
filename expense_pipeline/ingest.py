"""Stage 1: load the claims, the policy and the PDF documents."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

from .models import MANUAL_REVIEW, REJECTED, Claim, Document, Policy

TOTAL_LINE = re.compile(r"^\s*TOTAL\s+(-?\d+(?:\.\d{1,2})?)\s+[A-Z]{3}\s*$", re.MULTILINE)


def load_claims(path: Path) -> List[Claim]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [
            Claim(
                id=row["id"].strip(),
                amount_eur=Decimal(row["amount_eur"].strip()),
                description=row["description"].strip(),
                document=row["document"].strip(),
            )
            for row in csv.DictReader(handle)
        ]


def load_policy(path: Path) -> Policy:
    raw = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
    for name, outcome in raw["interpretation"].items():
        if outcome not in (REJECTED, MANUAL_REVIEW):
            raise ValueError(f"policy: '{name}' must be REJECTED or MANUAL_REVIEW, got {outcome}")
    return Policy(
        rules=tuple(raw["rules"]),
        limits={name: Decimal(value) for name, value in raw["limits_eur"].items()},
        interpretation=raw["interpretation"],
    )


def load_document(path: Path) -> Document:
    """Read a PDF. Raises an exception if the file is missing or damaged."""
    pages = PdfReader(path).pages
    raw_text = "\n".join(page.extract_text(extraction_mode="layout") for page in pages)
    text = "\n".join(line.rstrip() for line in raw_text.splitlines() if line.strip())
    # Hashing the normalised text finds a copy even if the PDF was saved again.
    content = " ".join(text.split()).encode() if text else path.read_bytes()
    return Document(
        name=path.name,
        text=text,
        printed_total=find_printed_total(text),
        fingerprint=hashlib.sha256(content).hexdigest(),
    )


def find_printed_total(text: str) -> Optional[Decimal]:
    matches = TOTAL_LINE.findall(text)
    return Decimal(matches[-1]) if matches else None
