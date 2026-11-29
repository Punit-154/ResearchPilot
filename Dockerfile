FROM python:3.11-slim

WORKDIR /app

# Install system dependencies needed for compiling packages and database connection
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to reduce container image size significantly
RUN pip install --no-cache-dir torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu

# Copy backend requirements and install dependencies
COPY backend/requirements.txt ./requirements.txt
# Filter out torch from requirements since CPU torch is already installed
RUN sed -i '/^torch==/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download and cache NLP models during build so Cloud Run instances don't hit timeouts on cold start
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
RUN python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
    AutoTokenizer.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'); \
    AutoModelForSequenceClassification.from_pretrained('MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli')"

# Copy application files
COPY backend/ ./backend/
COPY frontend/ ./frontend/

# Ensure runtime directories exist
RUN mkdir -p data/uploads

# Cloud Run injects $PORT (default 8080)
EXPOSE 8080

# Single worker is recommended because PyTorch DeBERTa-v3 uses ~2.5GB RAM per worker process
CMD ["sh", "-c", "uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
