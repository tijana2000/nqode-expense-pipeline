from decimal import Decimal

import pytest

from expense_pipeline.models import ClaimContext, Document
from expense_pipeline.rules import build_contexts, main_category
from helpers import claim, decision, facts, item


@pytest.mark.parametrize(
    "amount, category, expected",
    [
        (30.00, "meal", "APPROVED"),
        (30.01, "meal", "REJECTED"),
        (120.00, "accommodation", "APPROVED"),
        (120.01, "accommodation", "REJECTED"),
        (200.00, "equipment", "APPROVED"),
        (200.01, "equipment", "MANUAL_REVIEW"),
        (200.01, "software", "MANUAL_REVIEW"),
        (200.01, "services", "MANUAL_REVIEW"),
        (10.00, "other", "MANUAL_REVIEW"),
    ],
)
def test_limits_are_inclusive(amount, category, expected):
    assert decision(facts(item(amount, category))).decision == expected


@pytest.mark.parametrize(
    "amount, client, expected",
    [
        (80.00, "Acme Ltd", "APPROVED"),
        (80.01, "Acme Ltd", "REJECTED"),
        (60.00, "", "REJECTED"),  # no name, so the ordinary limit applies
        (60.00, "Invented Ltd", "REJECTED"),  # the name is not in the claim
    ],
)
def test_client_meal(amount, client, expected):
    extraction = facts(item(amount), is_client_meal=True, client_name=client)
    result = decision(extraction, description="Lunch with client, ACME Ltd.")
    assert result.decision == expected


def test_hotel_limit_is_per_night_and_ignores_other_items():
    stay = item(110, "accommodation")
    result = decision(facts(stay, item(20), item(10, "transport", transport_type="other")))
    assert (result.decision, result.category) == ("APPROVED", "accommodation")
    assert decision(facts(item(240, "accommodation", nights=2))).decision == "APPROVED"
    assert decision(facts(item(300, "accommodation", nights=2))).decision == "REJECTED"


def test_public_transport_is_approved_even_with_unclear_purpose():
    ride = item(30, "transport", transport_type="public")
    assert decision(facts(ride, business_purpose="UNCLEAR")).decision == "APPROVED"


@pytest.mark.parametrize(
    "purpose, expected",
    [
        ("CLEAR", "APPROVED"),
        ("UNCLEAR", "MANUAL_REVIEW"),
        ("CONTRADICTED", "MANUAL_REVIEW"),
        ("PERSONAL", "REJECTED"),
    ],
)
def test_taxi_depends_on_purpose(purpose, expected):
    ride = item(12, "transport", transport_type="taxi")
    assert decision(facts(ride, business_purpose=purpose)).decision == expected


@pytest.mark.parametrize("flag", ["is_alcohol", "is_personal"])
def test_excluded_items(flag):
    excluded = item(10, **{flag: True})
    assert decision(facts(excluded)).decision == "REJECTED"
    partly = decision(facts(excluded, item(15)))
    assert partly.decision == "MANUAL_REVIEW"
    assert "15.00 EUR" in partly.reasoning


def test_personal_item_claimed_as_something_else_is_rejected():
    items = [item(60, "equipment"), item(30, "other", is_personal=True)]
    assert decision(facts(*items, business_purpose="CONTRADICTED")).decision == "REJECTED"
    assert decision(facts(*items)).decision == "MANUAL_REVIEW"


def test_items_without_a_rule_count_towards_the_purchase_limit():
    course, book = item(150, "services"), item(60, "other")
    assert decision(facts(course, book)).decision == "MANUAL_REVIEW"


def test_amount_mismatch_applies_to_public_transport_too():
    result = decision(facts(item(10, "transport", transport_type="public")), claimed=30)
    assert (result.decision, result.amount_eur) == ("MANUAL_REVIEW", Decimal("10.00"))


def test_rejection_wins_over_manual_review():
    result = decision(facts(item(95)), context=ClaimContext(duplicate_of=["2"]))
    assert result.decision == "REJECTED"


def test_foreign_currency_goes_to_review():
    assert decision(facts(item(10), currency="USD")).decision == "MANUAL_REVIEW"


def test_category_with_the_largest_total_wins():
    items = [item(100, "software"), item(60, "equipment"), item(60, "equipment")]
    assert main_category(facts(*items)) == "equipment"


def test_duplicates_and_refunds_are_found_across_claims():
    claims = [claim(12, claim_id=i) for i in ("1", "2", "3", "4")]
    documents = {
        "1": Document("a.pdf", "text", None, "same"),
        "2": Document("b.pdf", "text", None, "same"),
        "3": Document("c.pdf", "scan", None, "other"),
        "4": Document("d.pdf", "credit", None, "credit"),
    }
    purchase = facts(item(12, "software"))
    refund = facts(item(-12, "software"), document_number="9/2026")
    contexts = build_contexts(
        claims, documents, {"1": purchase, "2": purchase, "3": purchase, "4": refund}
    )
    assert contexts["1"].duplicate_of == ["2", "3"]  # 3 is another scan of the same invoice
    assert contexts["4"].duplicate_of == []
    assert contexts["4"].refunded_claims == ["1", "2", "3"]
    result = decision(refund, context=contexts["4"])
    assert (result.decision, result.amount_eur) == ("MANUAL_REVIEW", Decimal("-12.00"))
