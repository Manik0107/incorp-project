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
import os
import json
import re
from json_repair import repair_json
from agno.models.openrouter import OpenRouter


# ─── LLM Prompt for intelligent extraction ────────────────────────────────────

EXTRACTION_LLM_PROMPT = """
You are an expert document analysis AI. You will receive OCR text from a document.

Your task is to:
1. Identify the document type: "lease agreement", "rental agreement", "water bill", or "others".
   - If it's a utility bill or sewage/wastewater bill, classify as "water bill".
   - If it's a lease or rental contract, classify as "rental agreement".
2. Extract personal details, address, and any identifiers found.
3. Return ONLY a valid JSON object — no explanation, no markdown, no code fences.

OUTPUT JSON SCHEMA:
{
  "document_type": "<lease agreement | rental agreement | water bill | others>",
  "document_id": "<primary ID/account number found>",
  "personal_details": {
    "full_name": "<full name of the primary party>",
    "first_name": "<first name>",
    "last_name": "<last name>",
    "father_name": "<father's name if present>",
    "date_of_birth": "<YYYY-MM-DD if present>",
    "gender": "<male | female | other | null>",
    "nationality": "<e.g. Indian>"
  },
  "address": {
    "full_address": "<complete address text>",
    "city": "<city>",
    "state": "<state>",
    "postal_code": "<postal code>",
    "country": "<country>"
  },
  "identifiers": {
    "aadhaar_number": "<if present>",
    "pan_number": "<if present>",
    "passport_number": "<if present>",
    "dl_number": "<if present>"
  }
}

RULES:
- Set fields to null if not found.
- Do NOT hallucinate data.
- Standardize dates to YYYY-MM-DD.
"""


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

    # Determine document type from LLM if available, otherwise fallback
    raw_type = str(parsed.get("document_type", "others")).lower().strip()
    
    if "water" in raw_type or "utility" in raw_type:
        document_type = "water bill"
    elif "lease" in raw_type or "rental" in raw_type or "rent" in raw_type:
        document_type = "rental agreement"
    elif raw_type in ("lease agreement", "rental agreement", "water bill", "others"):
        document_type = raw_type
    else:
        document_type = "others"
    
    document_id = parsed.get("document_id")
    if not document_id:
        document_id = identifiers.get("aadhaar_number") or identifiers.get("pan_number") or identifiers.get("passport_number") or identifiers.get("dl_number")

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

        elif engine_type == "llm":
            # ── LLM INTELLIGENT PATH ────────────────────────────────────────
            # Step 1: Docling OCR (already high priority in our stack)
            extract_result = docling_extract(file_path)
            full_text = extract_result.get("full_text", "")
            
            # Step 2: Intelligent LLM mapping over the OCR text
            parsed = self._run_llm_intelligent(full_text)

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

    def _run_llm_intelligent(self, full_text: str) -> dict:
        """Uses OpenRouter LLM to intelligently map text to schema."""
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return {}

        model_id = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")
        
        agent = Agent(
            model=OpenRouter(id=model_id, api_key=api_key),
            description="Intelligent Document Extractor.",
            # We skip output_schema here to use repair_json safely
        )
        
        prompt = f"{EXTRACTION_LLM_PROMPT}\n\n### OCR TEXT ###\n{full_text}"
        response = agent.run(prompt)
        content = response.content

        if isinstance(content, str):
            # Clean up potential markdown fences
            raw = re.sub(r"^```(?:json)?\s*", "", content.strip())
            raw = re.sub(r"\s*```$", "", raw)
            try:
                # Use repair_json to handle common LLM output issues
                return repair_json(raw, return_objects=True)
            except:
                return {}
        elif isinstance(content, dict):
            return content
        
        return {}
