"""Stage 3: the policy rules. Plain code, no AI: the same facts always give the same decision.

The most severe finding wins: REJECTED, then MANUAL_REVIEW, then APPROVED.
Three cases go straight to manual review, because the other rules would be meaningless:
an unreadable document, a credit note and an amount in another currency.
"""
from __future__ import annotations

import re
from collections import defaultdict
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from .extract import money
from .models import (
    APPROVED,
    MANUAL_REVIEW,
    REJECTED,
    Claim,
    ClaimContext,
    Document,
    Extraction,
    Finding,
    Policy,
    Result,
)

PURCHASES = ("equipment", "software", "services")


def decide(claim: Claim, facts: Extraction, context: ClaimContext, policy: Policy) -> Result:
    total = money(facts.total_amount)
    category = main_category(facts)

    if facts.currency.upper() not in ("EUR", "€"):
        finding = Finding(
            MANUAL_REVIEW,
            f"The document is in {facts.currency}, not in EUR",
            "the exchange rate and the amount in EUR",
        )
        return _result(claim, category, claim.amount_eur, [finding], [], facts)

    if total < 0 or facts.document_type == "credit_note":
        return _result(claim, category, total, [_credit_note(claim, total, context)], [], facts)

    findings: List[Finding] = []  # reasons against approval
    notes: List[str] = []  # rules that were checked and passed

    if context.duplicate_of:
        others = _claim_list(context.duplicate_of)
        findings.append(
            Finding(
                MANUAL_REVIEW,
                f"The same document is also attached to {others} (rule 9)",
                "which of these claims is valid, so that the expense is paid only once",
            )
        )
    if claim.amount_eur != total:
        findings.append(
            Finding(
                policy.interpretation["amount_mismatch"],
                f"The claim asks for {_eur(claim.amount_eur)}, but the document shows"
                f" {_eur(total)} (rule 8)",
                "whether the claim should be corrected to the document amount or a receipt"
                " is missing",
            )
        )
    _check_excluded_items(facts, total, findings)
    _check_purpose(facts, category, policy, findings)
    _check_limits(claim, facts, category, policy, findings, notes)
    return _result(claim, category, total, findings, notes, facts)


def failed_result(claim: Claim, document: Optional[Document], reason: str) -> Result:
    """Used when the AI step failed. The claim is never lost, a person decides instead."""
    printed = document.printed_total if document else None
    finding = Finding(
        MANUAL_REVIEW,
        f"The claim could not be processed automatically: {reason}",
        "the whole claim by hand, or run the pipeline again",
    )
    amount = claim.amount_eur if printed is None else printed
    return Result(claim.id, "other", amount, MANUAL_REVIEW, _explain([finding]))


def main_category(facts: Extraction) -> str:
    """The category with the largest total amount across the line items."""
    totals: Dict[str, Decimal] = defaultdict(Decimal)
    for item in facts.line_items:
        totals[item.category] += abs(money(item.amount))
    return max(totals, key=lambda name: totals[name])


def build_contexts(
    claims: List[Claim], documents: Dict[str, Document], facts: Dict[str, Extraction]
) -> Dict[str, ClaimContext]:
    """Find duplicates and refunds, which need a view of all the claims."""
    contexts = {claim.id: ClaimContext() for claim in claims}
    by_key: Dict[Tuple[str, ...], List[str]] = defaultdict(list)
    for claim in claims:
        if claim.id in documents:
            by_key[("content", documents[claim.id].fingerprint)].append(claim.id)
        if claim.id in facts:
            # Also catches a second scan of the same invoice, where the content differs.
            fact = facts[claim.id]
            number = _normalise(fact.document_number)
            if number:
                key = ("invoice", _normalise(fact.vendor), number, str(money(fact.total_amount)))
                by_key[key].append(claim.id)
    for ids in by_key.values():
        for claim_id in ids:
            known = contexts[claim_id].duplicate_of
            known.extend(other for other in ids if other != claim_id and other not in known)

    for credit_id, credit in facts.items():
        if credit.total_amount < 0:
            contexts[credit_id].refunded_claims = [
                other_id
                for other_id, other in facts.items()
                if _normalise(other.vendor) == _normalise(credit.vendor)
                and money(other.total_amount) == -money(credit.total_amount)
            ]
    return contexts


# -- individual rules -------------------------------------------------------
def _credit_note(claim: Claim, total: Decimal, context: ClaimContext) -> Finding:
    if context.refunded_claims:
        check = (
            f"whether it cancels {_claim_list(context.refunded_claims)} (same vendor and amount),"
            " so that both are settled together"
        )
    else:
        check = "which earlier purchase it refunds, because no matching claim is in this batch"
    if claim.amount_eur != total:
        check += f", and why the claim says {_eur(claim.amount_eur)}"
    return Finding(MANUAL_REVIEW, f"This is a credit note for {_eur(total)} (rule 10)", check)


def _check_excluded_items(facts: Extraction, total: Decimal, findings: List[Finding]) -> None:
    alcohol = [item for item in facts.line_items if item.is_alcohol]
    personal = [item for item in facts.line_items if item.is_personal and not item.is_alcohol]
    for items, label, rule in ((alcohol, "alcohol", 5), (personal, "personal items", 6)):
        if not items:
            continue
        amount = sum((money(item.amount) for item in items), Decimal(0))
        names = ", ".join(item.description for item in items)
        if label == "personal items" and facts.business_purpose == "CONTRADICTED":
            # Something else was bought than claimed, and it is at least partly private.
            message = f"{_clean(facts.purpose_explanation)}; personal items are not reimbursed"
            findings.append(Finding(REJECTED, f"{message} ({names}, rule {rule})"))
        elif amount >= total:
            message = f"The document contains only {label} ({names}), not reimbursed (rule {rule})"
            findings.append(Finding(REJECTED, message))
        else:
            message = f"The document includes {_eur(amount)} of {label} ({names}, rule {rule})"
            check = f"whether to reimburse only the remaining {_eur(total - amount)}"
            findings.append(Finding(MANUAL_REVIEW, message, check))


def _check_purpose(
    facts: Extraction, category: str, policy: Policy, findings: List[Finding]
) -> None:
    if category == "transport" and _transport_type(facts) == "public":
        return  # rule 2: public transport is always approved
    explanation = _clean(facts.purpose_explanation)
    if facts.business_purpose == "PERSONAL":
        findings.append(Finding(REJECTED, f"{explanation} (personal expense, rule 6)"))
    elif facts.business_purpose == "UNCLEAR":
        findings.append(
            Finding(
                policy.interpretation["unclear_purpose"],
                f"{explanation} (unclear business purpose, rule 7)",
                "with the employee what was bought and for which business need",
            )
        )
    elif facts.business_purpose == "CONTRADICTED":
        findings.append(
            Finding(
                policy.interpretation["contradicted_purpose"],
                f"{explanation} (doubtful business purpose, rule 7)",
                "with the employee whether the expense was really for business",
            )
        )


def _check_limits(
    claim: Claim,
    facts: Extraction,
    category: str,
    policy: Policy,
    findings: List[Finding],
    notes: List[str],
) -> None:
    limits = policy.limits

    stays = [item for item in facts.line_items if item.category == "accommodation"]
    if stays:
        rate = max(money(item.amount / item.nights) for item in stays)
        limit = limits["accommodation_per_night"]
        if rate > limit:
            message = f"{_eur(rate)} per night is over the {_eur(limit)} limit (rule 3)"
            findings.append(Finding(REJECTED, message))
        else:
            notes.append(f"{_eur(rate)} per night is within the {_eur(limit)} limit (rule 3)")

    meals = _subtotal(facts, ("meal",))
    if meals > 0:
        # The name must really be in the claim, so an invented name cannot raise the limit.
        name = _normalise(facts.client_name)
        with_client = facts.is_client_meal and name and name in _normalise(claim.description)
        limit = limits["client_meal"] if with_client else limits["meal"]
        kind = f"meal with client {facts.client_name}" if with_client else "meal"
        if meals > limit:
            message = f"{_eur(meals)} is over the {_eur(limit)} limit for a {kind} (rule 1)"
            if facts.is_client_meal and not with_client:
                message += ", and the client's name is not stated"
            findings.append(Finding(REJECTED, message))
        else:
            notes.append(f"{_eur(meals)} is within the {_eur(limit)} limit for a {kind} (rule 1)")

    # Items without a rule of their own, such as a book, count towards the main purchase.
    counted = PURCHASES + ("other",) if category in PURCHASES else PURCHASES
    purchases = _subtotal(facts, counted)
    if purchases > 0:
        limit = limits["auto_approve"]
        if purchases > limit:
            findings.append(
                Finding(
                    MANUAL_REVIEW,
                    f"{_eur(purchases)} for equipment, software or services is over the"
                    f" {_eur(limit)} limit for automatic approval (rule 4)",
                    "whether the purchase was needed and approved in advance",
                )
            )
        else:
            notes.append(
                f"{_eur(purchases)} is within the {_eur(limit)} limit for {category} (rule 4)"
                if category in PURCHASES
                else f"{_eur(purchases)} of purchases is within the {_eur(limit)} limit (rule 4)"
            )

    if category == "transport":
        kind = _transport_type(facts)
        if kind == "public":
            notes.append("public transport is always approved (rule 2)")
        elif kind == "taxi":
            notes.append("the taxi ride was for business (rule 2)")
        else:
            findings.append(_not_covered("this kind of transport"))
    elif category == "other" and not findings:
        findings.append(_not_covered("this kind of expense"))


def _not_covered(what: str) -> Finding:
    return Finding(
        MANUAL_REVIEW,
        f"The policy has no rule for {what}",
        "whether the company reimburses it",
    )


# -- helpers ----------------------------------------------------------------
def _subtotal(facts: Extraction, categories: Tuple[str, ...]) -> Decimal:
    amounts = [money(item.amount) for item in facts.line_items if item.category in categories]
    return sum(amounts, Decimal(0))


def _transport_type(facts: Extraction) -> str:
    """The strictest type wins: one taxi ride among bus tickets is checked as a taxi."""
    types = {item.transport_type for item in facts.line_items if item.category == "transport"}
    return next((name for name in ("taxi", "other", "public") if name in types), "other")


def _clean(sentence: str) -> str:
    return sentence.strip().rstrip(".")


def _normalise(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.casefold())


def _claim_list(ids: List[str]) -> str:
    return ("claim " if len(ids) == 1 else "claims ") + ", ".join(ids)


def _eur(amount: Decimal) -> str:
    return f"{amount:.2f} EUR"


def _result(
    claim: Claim,
    category: str,
    amount: Decimal,
    findings: List[Finding],
    notes: List[str],
    facts: Extraction,
) -> Result:
    for outcome in (REJECTED, MANUAL_REVIEW):
        deciding = [finding for finding in findings if finding.outcome == outcome]
        if deciding:
            return Result(claim.id, category, amount, outcome, _explain(deciding))
    reasoning = f"{_sentence(facts.summary)} {_sentence('; '.join(notes))}"
    return Result(claim.id, category, amount, APPROVED, reasoning)


def _explain(findings: List[Finding]) -> str:
    """One sentence with the reasons and, for manual review, one with the things to check."""
    text = _sentence("; ".join(finding.message for finding in findings))
    checks = [finding.check for finding in findings if finding.check]
    if findings[0].outcome == MANUAL_REVIEW and checks:
        text += " " + _sentence("Reviewer should check " + "; and ".join(checks))
    return text


def _sentence(text: str) -> str:
    text = " ".join(text.split()).rstrip(".")
    return text[:1].upper() + text[1:] + "."
