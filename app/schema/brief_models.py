"""
Pydantic models for the Document Intelligence Processor schema.
Matches the exact output structure required by project_brief.pdf.
"""

from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
import uuid


# ─── Field-level models ───────────────────────────────────────────────────────

class FieldValue(BaseModel):
    """Wraps a single extracted field with provenance and confidence."""
    value: Any = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_text: Optional[str] = None


class AddressValue(BaseModel):
    """Structured address — never returned as a raw blob."""
    street: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    postal_code: Optional[str] = None
    country: Optional[str] = None


class MonetaryAmount(BaseModel):
    """A single monetary amount found in the document."""
    amount: Optional[float] = None
    currency: str = "INR"
    label: Optional[str] = None      # e.g. "monthly rent", "security deposit"
    source_text: Optional[str] = None


# ─── Document fields dict ─────────────────────────────────────────────────────

class DocumentFields(BaseModel):
    """
    All seven required fields from the brief.
    Every field is a FieldValue so it carries confidence + source_text.
    All fields default to null — never omitted even if not found.
    """
    full_legal_name: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="Full legal name of the primary party"
    )
    full_address: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="Structured address broken into components"
    )
    issue_date: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="Document issue / effective / commencement date (YYYY-MM-DD)"
    )
    expiry_date: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="Document expiry or end date (YYYY-MM-DD), null if not present"
    )
    document_category: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="High-level category: legal, financial, identity, utility, etc."
    )
    document_type: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="Specific type: lease_agreement, utility_bill, aadhaar, pan, etc."
    )
    primary_language: FieldValue = Field(
        default_factory=lambda: FieldValue(),
        description="ISO 639-1 language code: en, hi, ta, etc."
    )
    monetary_amounts: FieldValue = Field(
        default_factory=lambda: FieldValue(value=[]),
        description="All monetary amounts found, each with label and context"
    )


# ─── Root output model ────────────────────────────────────────────────────────

class DocumentIntelligenceOutput(BaseModel):
    """
    Canonical output schema for the Document Intelligence Processor.
    Matches project_brief.pdf requirements exactly.
    """
    document_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())[:12],
        description="Unique identifier for this extraction run"
    )
    category: Optional[str] = None       # Mirror of fields.document_category.value
    type: Optional[str] = None           # Mirror of fields.document_type.value
    language: Optional[str] = None       # Mirror of fields.primary_language.value (ISO 639-1)
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Overall document-level confidence (weighted average of field confidences)"
    )
    fields: DocumentFields = Field(default_factory=DocumentFields)
    flags: List[str] = Field(default_factory=list)
    processing_errors: List[str] = Field(default_factory=list)
