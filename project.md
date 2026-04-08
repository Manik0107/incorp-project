1. Problem Definition (tight + unambiguous)

You’re not building “OCR + LLM”. You’re building a deterministic document normalization system.

Input
	•	PDF / Image (ID documents: Aadhaar, PAN, Passport, DL, etc.)

Output
	•	Strict, versioned JSON schema (no variability)

Core Requirements
	•	Deterministic extraction (no free-form LLM output)
	•	Schema-first design
	•	Fully local (no external API dependency)
	•	Containerized, network-accessible service

⸻

2. System Architecture (production-grade, not toy)

                ┌───────────────┐
                │   Client App  │
                └──────┬────────┘
                       │ HTTP (REST)
                       ▼
              ┌────────────────────┐
              │   API Layer        │  (FastAPI)
              └──────┬─────────────┘
                     │
         ┌───────────▼──────────────┐
         │  Document Processing     │
         │  Pipeline (Agno Agent)   │
         └───────────┬──────────────┘
                     │
      ┌──────────────▼──────────────┐
      │  Docling Extraction Layer   │
      │ (OCR + Layout + Structure)  │
      └──────────────┬──────────────┘
                     │
      ┌──────────────▼──────────────┐
      │ Metadata Normalization      │
      │ + Rule Engine              │
      └──────────────┬──────────────┘
                     │
      ┌──────────────▼──────────────┐
      │ Schema Enforcement Layer    │
      │ (Validation + Cleaning)     │
      └──────────────┬──────────────┘
                     │
                     ▼
              ┌──────────────┐
              │ JSON Output  │
              └──────────────┘


⸻

3. Key Design Decisions (non-negotiable)

3.1 No “LLM guessing”

If you let an LLM hallucinate fields → system becomes unreliable.

Use:
	•	Docling → extraction
	•	Rules + regex + mapping → structuring
	•	LLM (optional) → only fallback, not primary

⸻

3.2 Schema-first design

Define schema BEFORE writing code.

Recommended Output Schema (v1)

{
  "document_type": "aadhaar | pan | passport | driving_license | unknown",
  "document_id": "string",

  "personal_details": {
    "full_name": "string",
    "first_name": "string",
    "last_name": "string",
    "date_of_birth": "YYYY-MM-DD",
    "gender": "male | female | other | null",
    "nationality": "string"
  },

  "address": {
    "full_address": "string",
    "city": "string",
    "state": "string",
    "postal_code": "string",
    "country": "string"
  },

  "identifiers": {
    "aadhaar_number": "string",
    "pan_number": "string",
    "passport_number": "string",
    "dl_number": "string"
  },

  "metadata": {
    "source_type": "pdf | image",
    "confidence_score": 0.0,
    "extraction_time_ms": 0,
    "raw_text": "string"
  }
}

Important
	•	All fields MUST exist (nullable if missing)
	•	No dynamic keys
	•	Version it (schema_version)

⸻

4. Docling Integration (core extraction layer)

Why Docling
	•	Handles layout-aware parsing (critical for IDs)
	•	Outputs structured blocks (not just plain OCR)

Pipeline

Input File
   ↓
Docling Loader
   ↓
OCR + Layout Parsing
   ↓
Structured Output:
   - blocks
   - tables
   - text spans
   - coordinates

Expected Output (intermediate)

{
  "blocks": [
    {
      "text": "Name: John Doe",
      "bbox": [x1, y1, x2, y2],
      "type": "text"
    }
  ]
}


⸻

5. Metadata Extraction Layer

This is where most people screw up.

You need deterministic parsing, not “AI extraction”.

Approach

Step 1: Normalize text
	•	Lowercase
	•	Remove noise
	•	Standardize separators

Step 2: Field detection (rules)
Examples:

PAN_REGEX = r"[A-Z]{5}[0-9]{4}[A-Z]"
AADHAAR_REGEX = r"\d{4}\s\d{4}\s\d{4}"
DOB_REGEX = r"\d{2}/\d{2}/\d{4}"

Step 3: Key mapping

FIELD_MAP = {
    "name": ["name", "full name"],
    "dob": ["dob", "date of birth"],
    "gender": ["gender", "sex"]
}

Step 4: Extract values
Avoid fuzzy matching unless necessary.

⸻

6. Agno Framework Usage

Use Agno as orchestrator, not as a black-box AI.

Agent Responsibilities

Agent Pipeline:
1. Validate input
2. Call Docling extractor
3. Run metadata parser
4. Apply schema mapping
5. Validate output
6. Return JSON

DO NOT:
	•	Let agent decide schema
	•	Let agent “interpret” fields freely

⸻

7. API Layer (FastAPI)

Endpoint Design

POST /extract
Input

multipart/form-data
file: <pdf/image>

Output

{
  "status": "success",
  "data": { ...schema... }
}


⸻

Example FastAPI Skeleton

from fastapi import FastAPI, UploadFile

app = FastAPI()

@app.post("/extract")
async def extract(file: UploadFile):
    content = await file.read()

    result = pipeline.process(content)

    return {
        "status": "success",
        "data": result
    }


⸻

8. Validation Layer (critical)

Use Pydantic models.

from pydantic import BaseModel

class PersonalDetails(BaseModel):
    full_name: str | None
    date_of_birth: str | None
    gender: str | None

Reject invalid outputs early.

⸻

9. Dockerization (must be clean, reproducible)

Dockerfile

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]


⸻

docker-compose.yml

version: "3.9"

services:
  doc-extractor:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - .:/app


⸻

10. Local → Network Access

Key point you mentioned: accessible from other systems

Required:
	•	Bind to 0.0.0.0
	•	Use host machine IP

Example:

http://192.168.x.x:8000/docs


⸻

11. Performance Considerations

Bottlenecks
	•	OCR (CPU heavy)
	•	Large PDFs

Fixes
	•	Use batching for pages
	•	Cache repeated documents (hash-based)
	•	Optional GPU OCR (if needed)

⸻

12. Failure Modes (you need to handle)

Failure	Cause	Fix
Missing fields	Layout variance	fallback rules
Wrong extraction	OCR noise	regex validation
Multiple matches	ambiguous docs	priority rules
Garbage output	low-quality scan	confidence scoring


⸻

13. Testing Strategy

Must include:
	•	Aadhaar samples (clean + noisy)
	•	PAN cards (different formats)
	•	Scanned vs digital PDFs

Metrics:
	•	Field accuracy %
	•	Schema compliance %
	•	Extraction latency

⸻

14. Directory Structure

project/
│
├── app/
│   ├── api/
│   ├── agents/
│   ├── extraction/
│   │   └── docling_engine.py
│   ├── parsing/
│   │   └── rules.py
│   ├── schema/
│   │   └── models.py
│   └── pipeline.py
│
├── tests/
├── Dockerfile
├── docker-compose.yml
└── requirements.txt


⸻

15. What Will Break (be realistic)
	•	ID formats are NOT standardized → rules explode
	•	OCR errors → garbage-in garbage-out
	•	Multilingual docs → harder parsing
	•	Layout shifts → regex fails

If you ignore this, system will look good in demo and fail in real usage.

⸻

16. Minimal Viable Flow (implement this first)
	1.	Accept file
	2.	Run Docling → get raw text
	3.	Extract:
	•	name
	•	DOB
	•	one ID number
	4.	Return schema-compliant JSON

Then iterate.

⸻

17. Optional Enhancements (only after core is stable)
	•	Add document classifier (before extraction)
	•	Add confidence scoring per field
	•	Add feedback loop (human correction → improve rules)
	•	Add multilingual support

⸻

Bottom line

If you:
	•	rely on LLM → unstable system
	•	skip schema → inconsistent output
	•	skip validation → production failure

This is fundamentally a data engineering + parsing problem, not an AI problem.

⸻
