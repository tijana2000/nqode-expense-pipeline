"""Stage 2: the AI step. Turns one claim and its document into validated facts."""
from __future__ import annotations

import hashlib
import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pydantic import ValidationError

from .gemini import GeminiClient
from .models import Claim, Document, Extraction, Policy
from .prompt import build_system_prompt, build_user_prompt, response_schema

log = logging.getLogger(__name__)

MAX_ANSWERS = 3  # first answer plus two corrections


class UnreliableAnswer(Exception):
    """The model did not give a consistent answer, even after corrections."""


def money(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"))


def find_problems(facts: Extraction, document: Document) -> List[str]:
    """Check the model's numbers against each other and against the document."""
    problems = []
    total = money(facts.total_amount)
    items_total = sum((money(item.amount) for item in facts.line_items), Decimal(0))
    if not facts.line_items:
        problems.append("line_items is empty")
    elif items_total != total:
        problems.append(f"line item amounts add up to {items_total}, but total_amount is {total}")
    if document.printed_total is not None and total != document.printed_total:
        problems.append(
            f"total_amount is {total}, but the document says TOTAL {document.printed_total}"
        )
    if any(item.category == "accommodation" and item.nights < 1 for item in facts.line_items):
        problems.append("an accommodation line has nights = 0")
    return problems


class Extractor:
    def __init__(self, client: GeminiClient, policy: Policy, cache_dir: Optional[Path]) -> None:
        self._client = client
        self._system = build_system_prompt(policy)
        self._schema = response_schema()
        self._cache_dir = cache_dir

    def extract(self, claim: Claim, document: Document) -> Tuple[Extraction, str]:
        """Return the facts and the exact model version that produced them."""
        user_prompt = build_user_prompt(claim, document)
        cached = self._read_cache(user_prompt)
        if cached:
            return cached

        turns: List[Dict[str, str]] = [{"role": "user", "text": user_prompt}]
        problems: List[str] = []
        for _ in range(MAX_ANSWERS):
            answer = self._client.generate(self._system, turns, self._schema)
            try:
                facts = Extraction.model_validate_json(answer.text)
                problems = find_problems(facts, document)
            except ValidationError as error:
                problems = [f"{e['loc']}: {e['msg']}" for e in error.errors()[:5]]
            if not problems:
                self._write_cache(user_prompt, facts, answer.model_version)
                return facts, answer.model_version
            log.warning("  answer failed validation (%s), asking for a correction", problems[0])
            turns += [
                {"role": "model", "text": answer.text or "(empty)"},
                {
                    "role": "user",
                    "text": "Your answer has these problems: "
                    + "; ".join(problems)
                    + ". Read the document again and return the corrected JSON.",
                },
            ]
        raise UnreliableAnswer("; ".join(problems))

    # -- cache: a repeated or interrupted run does not spend the quota again --
    def _cache_path(self, user_prompt: str) -> Optional[Path]:
        if self._cache_dir is None:
            return None
        parts = [
            self._client.model,
            self._client.thinking_level,
            self._system,
            json.dumps(self._schema),
            user_prompt,
        ]
        return self._cache_dir / (hashlib.sha256("\0".join(parts).encode()).hexdigest() + ".json")

    def _read_cache(self, user_prompt: str) -> Optional[Tuple[Extraction, str]]:
        path = self._cache_path(user_prompt)
        if path is None or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            return Extraction.model_validate(entry["facts"]), entry["model_version"]
        except (ValueError, KeyError, TypeError):
            return None  # damaged entry: ask the model again

    def _write_cache(self, user_prompt: str, facts: Extraction, model_version: str) -> None:
        path = self._cache_path(user_prompt)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            entry = {"model_version": model_version, "facts": facts.model_dump()}
            path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
