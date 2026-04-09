from pydantic import BaseModel, ConfigDict, Field
from typing import Optional, Literal


class PersonalDetails(BaseModel):
    full_name: Optional[str] = None
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    father_name: Optional[str] = None            # PAN cards include father's name
    date_of_birth: Optional[str] = None          # Normalized to YYYY-MM-DD
    gender: Optional[Literal["male", "female", "other"]] = None
    nationality: Optional[str] = None


class Address(BaseModel):
    full_address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    postal_code: Optional[str] = None
    country: Optional[str] = None


class Identifiers(BaseModel):
    aadhaar_number: Optional[str] = None
    vid_number: Optional[str] = None             # VID : XXXX XXXX XXXX XXXX
    enrolment_number: Optional[str] = None       # EID: XXXX/XXXXX/XXXXX
    pan_number: Optional[str] = None
    passport_number: Optional[str] = None
    dl_number: Optional[str] = None


class Metadata(BaseModel):
    source_type: Literal["pdf", "image"]
    engine_used: Literal["local", "google", "llm"] = "local"  # Which OCR engine was used
    confidence_score: float = 0.0
    extraction_time_ms: int = 0
    ocr_applied: bool = False
    pages: int = 0
    blocks_count: int = 0
    raw_text: Optional[str] = None


class DocumentExtractionSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1.0", description="Schema version for forward compatibility")
    document_type: Literal["lease agreement", "rental agreement", "water bill", "others"]
    document_id: Optional[str] = None

    personal_details: PersonalDetails
    address: Address
    identifiers: Identifiers
    metadata: Metadata
