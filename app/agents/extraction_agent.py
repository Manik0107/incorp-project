"""
Agno-powered extraction agent.

Supports two extraction paths:

  LOCAL path (engine_type="local"):
    DoclingEngine → raw text → rules.py (regex) → schema validation

  GOOGLE path (engine_type="google"):
    GeminiEngine → LLM maps fields directly → schema validation
    (rules.py is bypassed — Gemini handles field understanding)
"""

from typing import Optional
from agno.agent import Agent
from agno.models.base import Model

from app.extraction.docling_engine import DoclingEngine
from app.extraction.google_engine import GeminiEngine
from app.parsing.rules import extract_metadata
from app.schema.models import (
    DocumentExtractionSchema,
    PersonalDetails,
    Address,
    Identifiers,
    Metadata,
)


# ─── Tool: Local extraction (Docling) ────────────────────────────────────────

def docling_extract(file_path: str) -> dict:
    """Run Docling OCR + layout extraction. Returns structured blocks + clean text."""
    engine = DoclingEngine()
    return engine.process_file(file_path)


# ─── Tool: Google extraction (Gemini) ────────────────────────────────────────

def google_extract(file_path: str) -> dict:
    """Run Gemini intelligent extraction. Returns pre-mapped llm_fields + raw text."""
    engine = GeminiEngine()
    return engine.process_file(file_path)


# ─── Tool: Deterministic rule parsing (local path only) ──────────────────────

def parse_fields(full_text: str, blocks: list) -> dict:
    """Run the deterministic rule engine over extracted text."""
    return extract_metadata(full_text, blocks)


# ─── Tool: Schema builder (shared by both paths) ─────────────────────────────

def build_schema(
    file_path: str,
    source_type: str,
    extract_result: dict,
    parsed: dict,
    engine_type: str = "local",
) -> dict:
    """
    Map extracted fields into DocumentExtractionSchema and validate via Pydantic.
    Returns a fully validated schema dict (model_dump).
    """
    identifiers = parsed.get("identifiers", {})
    personal = parsed.get("personal_details", {})
    address = parsed.get("address", {})

    # Determine document type from identifiers
    if identifiers.get("aadhaar_number"):
        document_type = "aadhaar"
        document_id = identifiers["aadhaar_number"]
    elif identifiers.get("pan_number"):
        document_type = "pan"
        document_id = identifiers["pan_number"]
    elif identifiers.get("passport_number"):
        document_type = "passport"
        document_id = identifiers["passport_number"]
    elif identifiers.get("dl_number"):
        document_type = "driving_license"
        document_id = identifiers["dl_number"]
    else:
        # Fallback: use document_type from LLM if available
        document_type = parsed.get("document_type", "unknown")
        document_id = parsed.get("document_id")

    payload = DocumentExtractionSchema(
        schema_version="1.0",
        document_type=document_type,
        document_id=document_id,
        personal_details=PersonalDetails(**personal),
        address=Address(**address),
        identifiers=Identifiers(**identifiers),
        metadata=Metadata(
            source_type=source_type,
            engine_used=engine_type,
            confidence_score=extract_result["metadata"].get("confidence_score", 0.95),
            extraction_time_ms=extract_result.get("extraction_time_ms", 0),
            ocr_applied=extract_result.get("ocr_applied", False),
            pages=extract_result.get("pages", 0),
            blocks_count=len(extract_result.get("blocks", [])),
            raw_text=extract_result.get("full_text", ""),
        ),
    )

    return payload.model_dump()


def _map_llm_fields_to_parsed(llm_fields: dict) -> dict:
    """
    Convert Gemini's flat JSON output into the nested structure
    that build_schema() expects (mirrors extract_metadata() output).
    """
    personal_raw = llm_fields.get("personal_details", {}) or {}
    address_raw  = llm_fields.get("address", {}) or {}
    ids_raw      = llm_fields.get("identifiers", {}) or {}

    # Normalise gender to lowercase
    gender = personal_raw.get("gender")
    if gender:
        gender = gender.lower()
        if gender not in ("male", "female", "other"):
            gender = None

    return {
        "document_type": llm_fields.get("document_type", "unknown"),
        "document_id":   llm_fields.get("document_id"),
        "personal_details": {
            "full_name":    personal_raw.get("full_name"),
            "first_name":   personal_raw.get("first_name"),
            "last_name":    personal_raw.get("last_name"),
            "father_name":  personal_raw.get("father_name"),
            "date_of_birth": personal_raw.get("date_of_birth"),
            "gender":       gender,
            "nationality":  personal_raw.get("nationality"),
        },
        "address": {
            "full_address": address_raw.get("full_address"),
            "city":         address_raw.get("city"),
            "state":        address_raw.get("state"),
            "postal_code":  address_raw.get("postal_code"),
            "country":      address_raw.get("country"),
        },
        "identifiers": {
            "aadhaar_number":  ids_raw.get("aadhaar_number"),
            "vid_number":      ids_raw.get("vid_number"),
            "enrolment_number": ids_raw.get("enrolment_number"),
            "pan_number":      ids_raw.get("pan_number"),
            "passport_number": ids_raw.get("passport_number"),
            "dl_number":       ids_raw.get("dl_number"),
        },
    }


# ─── Agno Agent ──────────────────────────────────────────────────────────────

class ExtractionAgent:
    """
    Agno-powered document extraction agent.

    LOCAL  path: Docling OCR → deterministic regex rules → Pydantic validation
    GOOGLE path: Gemini vision + LLM field mapping → Pydantic validation
    """

    def __init__(self, model: Optional[Model] = None):
        self._model = model

    def run(self, file_path: str, source_type: str = "pdf", engine_type: str = "local") -> dict:
        """
        Execute the full extraction pipeline with the chosen engine.
        Returns a validated DocumentExtractionSchema dict.
        """

        if engine_type == "google":
            # ── GOOGLE PATH ─────────────────────────────────────────────────
            # Step 1: Gemini vision — OCR + intelligent field mapping in one call
            extract_result = google_extract(file_path)

            # Step 2: Convert Gemini's flat JSON to our nested parsed structure
            llm_fields = extract_result.get("llm_fields", {})
            parsed = _map_llm_fields_to_parsed(llm_fields)

        else:
            # ── LOCAL PATH ──────────────────────────────────────────────────
            # Step 1: Docling OCR + layout extraction
            extract_result = docling_extract(file_path)

            # Step 2: Deterministic regex rule engine
            full_text = extract_result.get("full_text", "")
            blocks    = extract_result.get("blocks", [])
            parsed    = parse_fields(full_text, blocks)

        # Step 3: Pydantic schema construction + validation (shared by both paths)
        return build_schema(
            file_path=file_path,
            source_type=source_type,
            extract_result=extract_result,
            parsed=parsed,
            engine_type=engine_type,
        )
