"""
Universal Document Intelligence Agent — project_brief.pdf implementation.

Two extraction paths:
  LOCAL  path: Docling OCR → general_rules.py → DocumentIntelligenceOutput
  GOOGLE path: Gemini vision + LLM → DocumentIntelligenceOutput directly

Guarantees:
  - NEVER raises an exception (all failures → processing_errors[])
  - ALWAYS returns a valid DocumentIntelligenceOutput
  - ALWAYS includes all 7 required fields (null if not found)
  - Per-field confidence is meaningful (not hardcoded 1.0)
"""

import os
import json
import re
import hashlib
import time
from pathlib import Path
from typing import Optional, List
from app.schema.brief_models import (
    LeaseAgreementOutput,
    LeaseAgreementFields,
    FieldValue,
)
from app.extraction.docling_engine import DoclingEngine
from app.parsing.general_rules import extract_all_fields


# ─── Gemini prompt for the brief's schema ────────────────────────────────────

BRIEF_EXTRACTION_PROMPT = """
You are an expert Document Intelligence AI specializing in Residential Lease Agreements.
You will receive a document (PDF or image).

Your task is to extract exactly 10 core fields specifically for Lease Agreements.
Return ONLY a single valid JSON object.
CRITICAL: Do NOT include any explanations, greetings, or chain-of-thought text. Output MUST start with `{` and end with `}`.

REQUIRED JSON STRUCTURE:
{
  "document_type": "<rental aggrement | lease aggrement | water bill | others>",
  "landlord_name": "<Full legal name of the Landlord>",
  "landlord_address": "<Complete mailing address of the Landlord>",
  "tenant_name": "<Full legal name of the Tenant(s)>",
  "property_address": "<Complete physical address of the Premises being leased>",
  "residence_type": "<e.g., Single-family, Apartment, Condominium, Other>",
  "term_start_date": "<The lease commencement date in YYYY-MM-DD format, or null>",
  "term_end_date": "<The lease termination date in YYYY-MM-DD format, or null>",
  "monthly_rent": <Float representing the monthly rent amount, or null>,
  "rent_due_day": <Integer representing the day of the month rent is due, e.g. 6, or null>,
  "security_deposit": <Float representing the security deposit amount, or null>,
  "confidence_notes": {
    "document_type": <0.0-1.0>,
    "landlord_name": <0.0-1.0>,
    "landlord_address": <0.0-1.0>,
    "tenant_name": <0.0-1.0>,
    "property_address": <0.0-1.0>,
    "residence_type": <0.0-1.0>,
    "term_start_date": <0.0-1.0>,
    "term_end_date": <0.0-1.0>,
    "monthly_rent": <0.0-1.0>,
    "rent_due_day": <0.0-1.0>,
    "security_deposit": <0.0-1.0>
  },
  "source_texts": {
    "document_type": "<exact text>",
    "landlord_name": "<exact text>",
    "landlord_address": "<exact text>",
    "tenant_name": "<exact text>",
    "property_address": "<exact text>",
    "residence_type": "<exact text>",
    "term_start_date": "<exact text>",
    "term_end_date": "<exact text>",
    "monthly_rent": "<exact text>",
    "rent_due_day": "<exact text>",
    "security_deposit": "<exact text>"
  },
  "flags": ["<any issues or observations, e.g. 'document appears rotated', 'missing signatures'>"]
}

RULES:
- `document_type` constraint: If the document is a utility bill or lease agreement, you MUST classify it as "rental aggrement" perfectly matching the spelling here.
- All dates MUST be in YYYY-MM-DD format. Convert from any other format.
- For `monthly_rent` and `security_deposit`, output ONLY the numeric value (no currency symbols).
- If a checkbox is used for `residence_type`, output the text next to the checked box.
- If a field is genuinely absent, set it to null (don't fabricate).
- flags should note any irregularities.
"""


# ─── Removed _build_output_from_llm as Agno returns structured Pydantic natively ───

def _build_output_from_rules(rules_data: dict, doc_id: str, full_text: str,
                               extraction_time_ms: int) -> LeaseAgreementOutput:
    """Convert general_rules.py output into a LeaseAgreementOutput."""
    def fv(key: str) -> FieldValue:
        r = rules_data.get(key, {})
        return FieldValue(
            value=r.get("value"),
            confidence=r.get("confidence", 0.0),
            source_text=r.get("source_text"),
        )

    # Local rules engine doesn't support lease natively, so map best effort
    fields = LeaseAgreementFields(
        document_type=fv("document_type"),
        tenant_name=fv("full_legal_name"),
        property_address=fv("full_address"),
        term_start_date=fv("issue_date")
    )

    overall_conf = 0.5 

    return LeaseAgreementOutput(
        extraction_id=doc_id,
        confidence=overall_conf,
        fields=fields,
        flags=[],
        processing_errors=[],
    )


class DocumentAgent:
    """
    Universal Document Intelligence Agent for project_brief.pdf requirements.

    LOCAL  path: Docling OCR → general_rules.py → schema
    GOOGLE path: Gemini vision + LLM → schema directly (per-field confidence from model)

    NEVER raises — all errors → processing_errors[] in the output.
    """

    def run(self, file_path: str, engine_type: str = "local") -> LeaseAgreementOutput:
        start_time = time.time()
        errors: List[str] = []
        flags:  List[str] = []

        # Generate stable document_id from file hash
        try:
            with open(file_path, "rb") as f:
                doc_id = hashlib.sha256(f.read()).hexdigest()[:12]
        except Exception as e:
            doc_id = "unknown"
            errors.append(f"Could not compute document_id: {e}")

        # ── Step 1: Mandatory Docling OCR for everything ──────────────────────
        full_text = ""
        doc_metadata = {}
        try:
            engine = DoclingEngine()
            result = engine.process_file(file_path)
            full_text = result.get("full_text", "")
            doc_metadata = result.get("metadata", {})
            if not full_text.strip():
                flags.append("Empty text extracted — document may be image-only or corrupted")
        except Exception as e:
            errors.append(f"Docling extraction failed: {e}")
            flags.append("OCR failed — downstream engines may fail.")

        # ── Step 2: Save Intermediate OCR Output ─────────────────────────────
        try:
            doc_dir = os.path.join("output", doc_id)
            os.makedirs(doc_dir, exist_ok=True)
            
            # Save explicit extracted texts directly natively bypassing string-formatting
            with open(os.path.join(doc_dir, "raw_text.txt"), "w", encoding="utf-8") as f:
                f.write(full_text)

            # Store the localized metadata dictionaries directly beside the text payloads
            with open(os.path.join(doc_dir, "metadata.json"), "w", encoding="utf-8") as f:
                json.dump({
                    "document_id": doc_id,
                    "ocr_engine": "docling",
                    "metadata": doc_metadata,
                    "processing_errors": errors,
                    "flags": flags
                }, f, indent=2, ensure_ascii=False)

        except Exception as e:
            errors.append(f"Could not save intermediate OCR files: {e}")

        # ── Step 3: Run Engine Extraction ────────────────────────────────────
        if engine_type == "google" or engine_type == "llm":
            return self._run_llm(full_text, doc_id, errors, flags, start_time)
        else:
            return self._run_local(full_text, doc_id, errors, flags, start_time)

    # ── LOCAL PATH ─────────────────────────────────────────────────────────────

    def _run_local(self, full_text: str, doc_id: str,
                   errors: List[str], flags: List[str],
                   start_time: float) -> LeaseAgreementOutput:

        # Step 3.1: Rule-based general field extraction
        rules_data = {}
        try:
            rules_data = extract_all_fields(full_text)
        except Exception as e:
            errors.append(f"Rule engine failed: {e}")

        # Step 3: Build output
        try:
            extraction_time_ms = int((time.time() - start_time) * 1000)
            output = _build_output_from_rules(rules_data, doc_id, full_text, extraction_time_ms)
            output.processing_errors = errors
            output.flags = flags
            return output
        except Exception as e:
            errors.append(f"Schema construction failed: {e}")
            return LeaseAgreementOutput(
                extraction_id=doc_id,
                processing_errors=errors,
                flags=flags,
            )

    # ── AGNO LLM PATH (OPENROUTER) ──────────────────────────────────────────────

    def _run_llm(self, full_text: str, doc_id: str,
                 errors: List[str], flags: List[str],
                 start_time: float) -> LeaseAgreementOutput:
        try:
            from agno.agent import Agent
            from agno.models.openrouter import OpenRouter
            from json_repair import repair_json
            
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY not set in .env")

            model_id = os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")

            # We pass the full_text directly up to Nemotron context limits cleanly
            prompt = f"{BRIEF_EXTRACTION_PROMPT}\n\n### EXTRACTED OCR TEXT ###\n{full_text}\n\nThe document_id is {doc_id}."
            
            agent = Agent(
                model=OpenRouter(id=model_id, api_key=api_key),
                description="""You are an expert Document Intelligence AI.
Extract the required document schema properties perfectly matching the text provided.
Always output pure valid JSON. DO NOT EXPLAIN YOUR THINKING.""",
                # Do not set structured_outputs=True for Nemotron free; we parse it physically below
            )
            
            response = agent.run(prompt)
            output_content = response.content
            
            if isinstance(output_content, str):
                raw = re.sub(r"^```(?:json)?\s*", "", output_content.strip())
                raw = re.sub(r"\s*```$", "", raw)
                repaired_json = repair_json(raw, return_objects=True)
                
                if not isinstance(repaired_json, dict):
                    raise ValueError(f"Model unexpectedly returned unparseable sequence: {output_content[:200]}")
                    
                # The LLM outputs a flat dict per BRIEF_EXTRACTION_PROMPT.
                # Map it to the target nested LeaseAgreementFields
                fields = LeaseAgreementFields()
                conf_notes = repaired_json.get("confidence_notes", {})
                src_texts = repaired_json.get("source_texts", {})
                
                for key, val in repaired_json.items():
                    if hasattr(fields, key) and key not in ("confidence_notes", "source_texts", "flags"):
                        setattr(fields, key, FieldValue(
                            value=val,
                            confidence=float(conf_notes.get(key, 0.0) or 0.0),
                            source_text=src_texts.get(key)
                        ))
                
                output = LeaseAgreementOutput(
                    extraction_id=doc_id,
                    confidence=0.9,
                    fields=fields,
                    flags=repaired_json.get("flags", [])
                )
            else:
                output = output_content
            
            # Map any existing errors securely
            if getattr(output, "extraction_id", None) is None:
                output.extraction_id = doc_id
            output.processing_errors = (output.processing_errors or []) + errors
            output.flags = (output.flags or []) + flags

            return output

        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "503" in err_str or "quota" in err_str.lower():
                errors.append(
                    f"OpenRouter quota limit reached or server overloaded: {err_str}"
                )
            else:
                errors.append(f"LLM engine failed: {err_str}")
            flags.append("LLM extraction failed — output is empty")
            return LeaseAgreementOutput(
                extraction_id=doc_id,
                processing_errors=errors,
                flags=flags,
            )
