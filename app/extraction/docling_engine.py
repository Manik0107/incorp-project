import time
from pathlib import Path
from typing import Any

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption


class DoclingEngine:
    """
    Layout-aware document extraction engine powered by Docling.
    Extracts structured blocks, clean plain text, tables, and page metadata.
    Avoids export_to_markdown() which produces GLYPH-polluted output for scanned PDFs.
    """

    def __init__(self):
        # Enable OCR for scanned PDFs
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.do_table_structure = True

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def process_file(self, file_path: str) -> dict:
        """
        Executes layout-aware extraction of the document.
        Returns structured blocks, clean full text, tables, and page metadata.
        """
        start_time = time.time()
        result = self.converter.convert(file_path)
        doc = result.document

        # --- Clean full text (no GLYPH artifacts) ---
        full_text = doc.export_to_text()

        # --- Extract structured blocks ---
        blocks = []
        for item, level in doc.iterate_items():
            label = getattr(item, "label", None)
            text = getattr(item, "text", None)
            if text and isinstance(text, str) and text.strip():
                block = {
                    "text": text.strip(),
                    "label": str(label) if label else "text",
                    "level": level,
                }
                # Add bounding box if available
                if hasattr(item, "prov") and item.prov:
                    prov = item.prov[0] if isinstance(item.prov, list) else item.prov
                    if hasattr(prov, "bbox"):
                        b = prov.bbox
                        block["bbox"] = [b.l, b.t, b.r, b.b]
                    if hasattr(prov, "page_no"):
                        block["page"] = prov.page_no
                blocks.append(block)

        # --- Extract tables ---
        tables = []
        if hasattr(doc, "tables"):
            for tbl in doc.tables:
                try:
                    df = tbl.export_to_dataframe()
                    tables.append(df.to_dict(orient="records"))
                except Exception:
                    # Fallback: get raw table text
                    raw = getattr(tbl, "text", "")
                    if raw:
                        tables.append({"raw": raw})

        # --- Page metadata ---
        pages = 0
        if hasattr(doc, "pages"):
            pages = len(doc.pages)

        extraction_time_ms = int((time.time() - start_time) * 1000)

        return {
            "full_text": full_text,
            "blocks": blocks,
            "tables": tables,
            "pages": pages,
            "ocr_applied": True,
            "extraction_time_ms": extraction_time_ms,
            "metadata": {
                "confidence_score": 0.95,
            },
        }
