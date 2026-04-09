"""
Pydantic models for the Proof of Address (POA) schema.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
import uuid

class FieldValue(BaseModel):
    """Wraps a single extracted field with provenance and confidence."""
    value: Any = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source_text: Optional[str] = None

class LeaseAgreementFields(BaseModel):
    """
    Fields extracted exclusively for Residential Lease Agreements.
    """
    document_type: FieldValue = Field(default_factory=FieldValue)
    landlord_name: FieldValue = Field(default_factory=FieldValue)
    landlord_address: FieldValue = Field(default_factory=FieldValue)
    tenant_name: FieldValue = Field(default_factory=FieldValue)
    property_address: FieldValue = Field(default_factory=FieldValue)
    residence_type: FieldValue = Field(default_factory=FieldValue)
    term_start_date: FieldValue = Field(default_factory=FieldValue)
    term_end_date: FieldValue = Field(default_factory=FieldValue)
    monthly_rent: FieldValue = Field(default_factory=FieldValue)
    rent_due_day: FieldValue = Field(default_factory=FieldValue)
    security_deposit: FieldValue = Field(default_factory=FieldValue)

class LeaseAgreementOutput(BaseModel):
    """
    Canonical output schema for the Lease Agreement Intelligence Processor.
    """
    extraction_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    fields: LeaseAgreementFields = Field(default_factory=LeaseAgreementFields)
    flags: List[str] = Field(default_factory=list)
    processing_errors: List[str] = Field(default_factory=list)
