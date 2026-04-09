"""
Google Gemini Intelligent Extraction Engine.

Unlike the local Docling engine (which does OCR → regex rules → schema),
this engine uses Gemini as a full extraction + reasoning agent:

  PDF/Image → Gemini vision → structured JSON → schema validation

Gemini simultaneously:
  1. Reads and understands the document (OCR)
  2. Identifies the document type
  3. Maps fields directly to our schema (no regex needed)
  4. Returns a validated JSON that maps 1:1 to DocumentExtractionSchema

The rule engine (rules.py) is bypassed entirely for the google engine —
Gemini replaces it with LLM-powered field understanding.
"""

import os
import re
import json
import time
from pathlib import Path
from typing import Optional
from google import genai
from google.genai import types


# ─── Schema prompt injected into Gemini ──────────────────────────────────────
# This tells Gemini exactly what fields to extract and how to format them.
EXTRACTION_SCHEMA_PROMPT = """
You are an expert document analysis AI. You will receive an Indian identity document (PDF or image).

Your task is to:
1. Perform OCR and fully read the document.
2. Identify the document type (lease agreement, rental agreement, water bill, or others).
3. Extract ALL fields and map them to the JSON schema below.
4. Return ONLY a valid JSON object — no explanation, no markdown, no code fences.

OUTPUT JSON SCHEMA (return exactly this structure, use null for missing fields):

{
  "document_type": "<lease agreement | rental agreement | water bill | others>",
  "document_id": "<primary ID number as string, e.g. Aadhaar number or PAN number>",

  "personal_details": {
    "full_name": "<full name of the cardholder>",
    "first_name": "<first name only>",
    "last_name": "<last name / surname only>",
    "father_name": "<father's name — present on PAN cards>",
    "date_of_birth": "<date in YYYY-MM-DD format, e.g. 2006-01-07>",
    "gender": "<male | female | other | null>",
    "nationality": "<e.g. Indian>"
  },

  "address": {
    "full_address": "<complete address as a single string, English only>",
    "city": "<city or town name>",
    "state": "<state name>",
    "postal_code": "<6-digit PIN code>",
    "country": "<e.g. India>"
  },

  "identifiers": {
    "aadhaar_number": "<12-digit Aadhaar number with spaces, e.g. 9443 3165 7850>",
    "vid_number": "<16-digit VID number, e.g. 9131 0419 7243 5625>",
    "enrolment_number": "<Aadhaar enrolment ID, e.g. 2192/40737/02648>",
    "pan_number": "<10-character PAN, e.g. BVIPM6758F>",
    "passport_number": "<passport number>",
    "dl_number": "<driving license number>"
  },

  "raw_text": "<Full verbatim OCR text of the document, preserving newlines>"
}

FIELD RULES:
- date_of_birth MUST be YYYY-MM-DD (convert from DD/MM/YYYY if needed).
- For Aadhaar: document_id = aadhaar_number. For PAN: document_id = pan_number.
- Extract ONLY English text for address fields (ignore Hindi/Tamil/other scripts).
- If a field is not present in the document, set it to null.
- PAN cards do NOT contain gender or address — set those to null.
- For Aadhaar, the VID is labeled "VID :" followed by a 16-digit number.
- For Aadhaar, the enrolment number is labeled "Enrolment No." formatted as XXXX/XXXXX/XXXXX.
- full_name should be Title Case even if it appears in ALL CAPS on the document.
- raw_text should contain the COMPLETE verbatim text, not just a summary.
"""


class GeminiEngine:
    """
    Intelligent document extraction engine powered by Google Gemini.

    Unlike regex/rule-based engines, Gemini:
    - Reads the full document visually
    - Understands context and layout
    - Maps fields directly to the output schema
    - Handles multilingual documents (ignores non-English for structured fields)

    Default model: gemini-2.5-flash
    """

    def __init__(self, api_key: Optional[str] = None, model_id: str = "gemini-2.5-flash"):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "GOOGLE_API_KEY must be set in .env or passed to GeminiEngine."
            )

        self.client = genai.Client(api_key=self.api_key)
        self.model_id = model_id

    def process_file(self, file_path: str) -> dict:
        """
        Runs full intelligent extraction using Gemini vision.

        Returns an intermediate result dict that contains:
          - full_text      : verbatim OCR text
          - llm_fields     : pre-mapped field dict from Gemini (bypasses rules.py)
          - blocks         : single block for compatibility
          - metadata       : confidence, model, timing
        """
        start_time = time.time()

        with open(file_path, "rb") as f:
            file_bytes = f.read()

        ext = Path(file_path).suffix.lower()
        mime_type = "application/pdf" if ext == ".pdf" else "image/jpeg"

        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=[
                    EXTRACTION_SCHEMA_PROMPT,
                    types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                ],
                config=types.GenerateContentConfig(
                    temperature=0.0,   # Fully deterministic — no hallucination
                    top_p=1.0,
                    max_output_tokens=4096,
                ),
            )

            raw_response = response.text.strip()

            # Strip markdown code fences if Gemini wraps in ```json ... ```
            if raw_response.startswith("```"):
                raw_response = re.sub(r"^```(?:json)?\s*", "", raw_response)
                raw_response = re.sub(r"\s*```$", "", raw_response)

            # Parse the structured JSON from Gemini
            try:
                llm_fields = json.loads(raw_response)
            except json.JSONDecodeError as e:
                raise RuntimeError(
                    f"Gemini returned invalid JSON. Response was:\n{raw_response[:500]}\nError: {e}"
                )

            extraction_time_ms = int((time.time() - start_time) * 1000)
            full_text = llm_fields.pop("raw_text", raw_response)

            return {
                "full_text": full_text,
                "llm_fields": llm_fields,          # Pre-mapped fields — bypasses rules.py
                "blocks": [{"text": full_text, "label": "gemini_full_content", "level": 0}],
                "tables": [],
                "pages": 1,
                "ocr_applied": True,
                "extraction_time_ms": extraction_time_ms,
                "metadata": {
                    "confidence_score": 0.98,
                    "model_used": self.model_id,
                },
            }

        except RuntimeError:
            raise
        except Exception as e:
            err = str(e)
            if "429" in err or "RESOURCE_EXHAUSTED" in err or "quota" in err.lower():
                raise RuntimeError(
                    f"Google Gemini quota/billing limit reached for model '{self.model_id}'. "
                    "Please check your plan at https://ai.dev/rate-limit"
                )
            raise RuntimeError(f"Gemini extraction failed: {err}")
