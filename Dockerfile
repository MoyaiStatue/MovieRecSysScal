FROM python:3.10-slim

WORKDIR /app

# Install system deps (needed for FAISS, torch, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*


# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -------------------------
# 4. Download the model during build
# -------------------------
# Replace "all-MiniLM-L6-v2" with the one in your manifest
RUN python - <<EOF
from sentence_transformers import SentenceTransformer
SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").save("/app/models/all-MiniLM-L6-v2")
EOF

# Copy ONLY the files needed for inference
COPY api/ api/
COPY artifacts_model/ artifacts_model/
COPY frontend/ frontend/

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
