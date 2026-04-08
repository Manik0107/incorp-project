FROM python:3.11-slim

# Install system dependencies if required for Docling/OCR
# RUN apt-get update && apt-get install -y ffmpeg libsm6 libxext6 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# For standard layout parsing via Pip (though we use `uv` locally, pip install from requirements.txt works well in docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
