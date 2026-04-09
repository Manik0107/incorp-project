import os
import json
import time
from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import tempfile
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

from app.pipeline import DocumentPipeline
from app.agents.document_agent import DocumentAgent
from app.schema.brief_models import LeaseAgreementOutput

app = FastAPI(
    title="Document Normalization API",
    version="1.0.0",
    description=(
        "Extracts structured metadata from Indian ID documents (Aadhaar, PAN, etc.) "
        "using either local Docling OCR or Google Gemini vision."
    ),
)
pipeline = DocumentPipeline()
document_agent = DocumentAgent()

# Default engine from env (falls back to "local")
DEFAULT_ENGINE = os.getenv("OCR_ENGINE_DEFAULT", "local")


@app.post("/extract")
async def extract(
    file: UploadFile,
    engine: str = Query(
        default=None,
        description=(
            "OCR engine to use:\n"
            "  - **local** → Docling (offline, no API key needed)\n"
            "  - **google** → Gemini 2.0 Flash (cloud, requires GOOGLE_API_KEY in .env)"
        ),
    ),
):
    """
    Extract structured metadata from an uploaded PDF or image.

    - **local** engine: fully offline, uses Docling OCR + layout parsing.
    - **google** engine: uses Google Gemini 2.0 Flash for higher accuracy on complex docs.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename missing")

    # Resolve engine — query param → env default → "local"
    engine_type = engine or DEFAULT_ENGINE
    if engine_type not in ("local", "llm"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid engine '{engine_type}'. Must be 'local' or 'llm'.",
        )

    # Validate OpenRouter API key is set before proceeding
    if engine_type == "llm" and not os.getenv("OPENROUTER_API_KEY"):
        raise HTTPException(
            status_code=400,
            detail="OPENROUTER_API_KEY is not set in .env. Cannot use 'llm' engine.",
        )

    ext = os.path.splitext(file.filename)[1].lower()

    # Save upload to temp file for processing
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        try:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read upload: {str(e)}")

    try:
        source_type = "pdf" if ext == ".pdf" else "image"

        result = pipeline.process(
            tmp_path,
            source_type=source_type,
            engine_type=engine_type,
        )

        # ── Save FULL metadata output ──────────────────────────────────────────
        base_name = os.path.splitext(file.filename)[0]
        output_dir = os.path.join("output", base_name)
        os.makedirs(output_dir, exist_ok=True)
        doc_id = result.get("document_id") or str(int(time.time()))
        output_path = os.path.join(output_dir, f"metadata_{doc_id}.json")

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        # ── API response: truncate raw_text to keep payload light ─────────────
        api_result = dict(result)
        if api_result.get("metadata") and api_result["metadata"].get("raw_text"):
            api_result = {**api_result}
            api_result["metadata"] = {
                **api_result["metadata"],
                "raw_text": api_result["metadata"]["raw_text"][:500]
                + "... [truncated — full text in output/]",
            }

        return {
            "status": "success",
            "engine_used": engine_type,
            "output_file": output_path,
            "data": api_result,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "engines": {
            "local": "available",
            "google": "available" if os.getenv("GOOGLE_API_KEY") else "unavailable — set GOOGLE_API_KEY in .env",
        },
        "default_engine": DEFAULT_ENGINE,
        "endpoints": {
            "POST /extract": "Indian ID card extraction (Aadhaar, PAN) — existing schema",
            "POST /process": "Universal Document Intelligence — project_brief.pdf schema",
        }
    }


@app.post("/process")
async def process_document(
    file: UploadFile,
    engine: str = Query(
        default=None,
        description=(
            "OCR engine:\n"
            "  - **local** → Docling + rule engine (offline)\n"
            "  - **llm** → OpenRouter Agno Agent LLM (requires OPENROUTER_API_KEY)"
        ),
    ),
):
    """
    Universal Document Intelligence Processor — implements Proof of Address.

    Extracts strictly 10 core fields from Residential Lease Agreements:
    - landlord_name
    - landlord_address
    - tenant_name
    - property_address
    - residence_type
    - term_start_date
    - term_end_date
    - monthly_rent
    - rent_due_day
    - security_deposit

    **NEVER returns HTTP 500** — all failures are captured in `processing_errors[]`.
    Always returns valid JSON matching the brief's output schema.
    """
    if not file.filename:
        # Even with no filename, return a valid schema (not an exception)
        return LeaseAgreementOutput(
            processing_errors=["No filename provided in upload"]
        ).model_dump()

    engine_type = engine or DEFAULT_ENGINE
    if engine_type not in ("local", "llm"):
        engine_type = "local"

    ext = os.path.splitext(file.filename)[1].lower()

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        try:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        except Exception as e:
            return LeaseAgreementOutput(
                processing_errors=[f"Failed to read uploaded file: {e}"]
            ).model_dump()

    try:
        # Run the DocumentAgent — NEVER raises
        result = document_agent.run(tmp_path, engine_type=engine_type)

        # Save full output to output/<filename>/brief_<extraction_id>.json
        base_name = os.path.splitext(file.filename)[0]
        output_dir = os.path.join("output", base_name)
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f"brief_{result.extraction_id}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result.model_dump(), f, indent=2, ensure_ascii=False)

        return {
            "status": "success",
            "engine_used": engine_type,
            "output_file": out_path,
            "data": result.model_dump(),
        }

    except Exception as e:
        # Last-resort safety net — should never be reached
        from app.schema.brief_models import LeaseAgreementOutput as LAO
        fallback = LAO(processing_errors=[f"Unexpected system error: {e}"])
        return {"status": "error", "data": fallback.model_dump()}

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
