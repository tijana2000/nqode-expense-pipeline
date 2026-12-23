"""Runs the stages in order: load, extract with AI, decide with rules, save."""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

from .extract import Extractor, UnreliableAnswer
from .gemini import DailyQuotaExceeded, ServiceUnavailable
from .ingest import load_document
from .models import Claim, Document, Extraction, Policy, Result
from .rules import build_contexts, decide, failed_result

log = logging.getLogger(__name__)


def run(
    claims: List[Claim], documents_dir: Path, policy: Policy, extractor: Extractor
) -> Tuple[List[Result], List[dict]]:
    """Return the results in the order of the claims, plus an audit record for each claim."""
    documents: Dict[str, Document] = {}
    facts: Dict[str, Extraction] = {}
    versions: Dict[str, str] = {}
    failures: Dict[str, str] = {}
    quota_used_up = False

    for position, claim in enumerate(claims, start=1):
        log.info("[%d/%d] claim %s, %s", position, len(claims), claim.id, claim.document)
        try:
            documents[claim.id] = load_document(documents_dir / claim.document)
        except Exception as error:  # pypdf raises many different types for damaged files
            failures[claim.id] = f"the document could not be opened ({type(error).__name__})"
            continue
        if not documents[claim.id].text:
            failures[claim.id] = "the document has no readable text (probably a scan)"
            continue
        if quota_used_up:
            failures[claim.id] = "the daily limit of the AI service is used up"
            continue
        try:
            facts[claim.id], versions[claim.id] = extractor.extract(claim, documents[claim.id])
        except DailyQuotaExceeded:
            quota_used_up = True
            failures[claim.id] = "the daily limit of the AI service is used up"
        except ServiceUnavailable:
            failures[claim.id] = "the AI service was not available"
        except UnreliableAnswer as error:
            log.warning("  no consistent answer: %s", error)
            failures[claim.id] = "the AI model could not read the document reliably"

    # Decisions come last, because duplicates and refunds are visible only across all claims.
    contexts = build_contexts(claims, documents, facts)
    results, audit = [], []
    for claim in claims:
        if claim.id in facts:
            result = decide(claim, facts[claim.id], contexts[claim.id], policy)
        else:
            result = failed_result(claim, documents.get(claim.id), failures[claim.id])
        results.append(result)
        audit.append(
            {
                "id": claim.id,
                "description": claim.description,
                "document": claim.document,
                "model_version": versions.get(claim.id),
                "ai_facts": facts[claim.id].model_dump() if claim.id in facts else None,
                "failure": failures.get(claim.id),
                "decision": result.decision,
            }
        )
    return results, audit


def save_results(path: Path, results: List[Result]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "category", "amount_eur", "decision", "reasoning"])
        for r in results:
            writer.writerow([r.id, r.category, f"{r.amount_eur:.2f}", r.decision, r.reasoning])


def save_audit(path: Path, audit: List[dict]) -> None:
    lines = (json.dumps(record, ensure_ascii=False) for record in audit)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
