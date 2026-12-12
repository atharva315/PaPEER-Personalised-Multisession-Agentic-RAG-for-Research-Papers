FROM python:3.12

WORKDIR /app

# Local Unstructured PDF layout inference requires system PDF, OCR, libmagic,
# and image-inference libraries. No remote document-parsing service is used.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libmagic1 \
    poppler-utils \
    tesseract-ocr \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Keep the core application requirements separate from the optional,
# heavier document-ingestion stack.
COPY requirements.txt requirements-ingestion.txt ./
RUN pip install --no-cache-dir -r requirements.txt -r requirements-ingestion.txt

# Cache local inference model weights and persist extracted document assets.
ENV DO_NOT_TRACK=true
ENV HF_HOME=/app/model_cache
RUN mkdir -p /app/document_assets /app/model_cache
VOLUME ["/app/document_assets", "/app/model_cache"]

COPY backend/ backend/
COPY documents/ documents/
COPY app.py .
COPY evaluate.py .
COPY main.py .
COPY goldens.json .

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
