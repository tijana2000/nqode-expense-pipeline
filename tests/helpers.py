"""Small builders, so that each test shows only the facts it is about."""
from decimal import Decimal
from pathlib import Path

from expense_pipeline.ingest import load_policy
from expense_pipeline.models import Claim, ClaimContext, Extraction, LineItem
from expense_pipeline.rules import decide

ROOT = Path(__file__).parent.parent
POLICY = load_policy(ROOT / "data" / "policy.json")


def item(amount, category="meal", **changes):
    values = dict(
        description="Item",
        amount=amount,
        category=category,
        nights=1 if category == "accommodation" else 0,
        transport_type="none",
        is_alcohol=False,
        is_personal=False,
    )
    return LineItem(**{**values, **changes})


def facts(*items, **changes):
    values = dict(
        vendor="Vendor",
        document_number="1/2026",
        document_type="receipt",
        currency="EUR",
        total_amount=round(sum(i.amount for i in items), 2),
        line_items=list(items),
        summary="An expense",
        is_client_meal=False,
        client_name="",
        purpose_explanation="The claim fits the document.",
        business_purpose="CLEAR",
    )
    return Extraction(**{**values, **changes})


def claim(amount, description="Description", claim_id="1", document="a.pdf"):
    return Claim(claim_id, Decimal(str(amount)), description, document)


def decision(extraction, claimed=None, description="Description", context=None):
    amount = extraction.total_amount if claimed is None else claimed
    return decide(claim(amount, description), extraction, context or ClaimContext(), POLICY)
