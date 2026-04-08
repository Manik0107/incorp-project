from app.agents.extraction_agent import ExtractionAgent


class DocumentPipeline:
    """
    Thin orchestration layer that delegates to the Agno ExtractionAgent.
    Supports two OCR engines:
      - "local"  : Docling (offline, no API key needed)
      - "google" : Gemini 2.0 Flash (cloud, requires GOOGLE_API_KEY)
    """

    def __init__(self):
        self.agent = ExtractionAgent()

    def process(self, file_path: str, source_type: str = "pdf", engine_type: str = "local") -> dict:
        """
        Run the full document extraction pipeline.

        Args:
            file_path:   Path to the uploaded PDF or image file.
            source_type: "pdf" | "image"
            engine_type: "local" (Docling) | "google" (Gemini 2.0 Flash)

        Returns:
            A fully validated DocumentExtractionSchema dict.
        """
        return self.agent.run(file_path=file_path, source_type=source_type, engine_type=engine_type)
