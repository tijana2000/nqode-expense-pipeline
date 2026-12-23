"""Data structures shared by all pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

APPROVED = "APPROVED"
REJECTED = "REJECTED"
MANUAL_REVIEW = "MANUAL_REVIEW"

Category = Literal[
    "meal", "transport", "accommodation", "equipment", "software", "services", "other"
]


# --------------------------------------------------------------------------
# What the AI model returns. The JSON schema sent to the API is generated from
# these classes, and the answer is validated against them.
# The order matters: the model explains itself before it gives a verdict.
# --------------------------------------------------------------------------
class LineItem(BaseModel):
    description: str = Field(description="Item text as printed on the document")
    amount: float = Field(description="Total for this line, not the unit price")
    category: Category
    nights: int = Field(ge=0, description="Nights covered by this line, 0 if not accommodation")
    transport_type: Literal["none", "public", "taxi", "other"]
    is_alcohol: bool
    is_personal: bool


class Extraction(BaseModel):
    vendor: str
    document_number: str
    document_type: Literal["invoice", "receipt", "ticket", "credit_note", "other"]
    currency: str = Field(description="ISO code, for example EUR")
    total_amount: float
    line_items: List[LineItem]
    summary: str = Field(description="What was bought and what for, at most 15 words")
    is_client_meal: bool
    client_name: str = Field(description="Client named in the claim, empty string if none")
    purpose_explanation: str = Field(
        description="One sentence with the evidence for the business_purpose value"
    )
    business_purpose: Literal["CLEAR", "UNCLEAR", "CONTRADICTED", "PERSONAL"]


# --------------------------------------------------------------------------
# Pipeline inputs and outputs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Claim:
    id: str
    amount_eur: Decimal
    description: str
    document: str


@dataclass(frozen=True)
class Document:
    name: str
    text: str
    printed_total: Optional[Decimal]  # read by code, used to verify the model
    fingerprint: str


@dataclass(frozen=True)
class Policy:
    rules: Tuple[str, ...]
    limits: Dict[str, Decimal]
    interpretation: Dict[str, str]


@dataclass(frozen=True)
class Finding:
    """One policy rule that stops a claim from being approved."""

    outcome: str  # REJECTED or MANUAL_REVIEW
    message: str
    check: str = ""  # what the reviewer should check


@dataclass
class ClaimContext:
    """Facts that are only visible when looking at all the claims together."""

    duplicate_of: List[str] = field(default_factory=list)
    refunded_claims: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class Result:
    id: str
    category: str
    amount_eur: Decimal
    decision: str
    reasoning: str
