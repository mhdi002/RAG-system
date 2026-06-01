# ═══════════════════════════════════════════════════════════════
# RAG System — Dockerfile
# Multi-stage build: deps layer + app layer
#
# Build args (all overridable at docker build time):
#   TEXT_EMBED_MODEL_PATH  : path inside container to the GGUF
#   VISION_EMBED_MODEL     : HuggingFace model id
#   LLM_MODEL              : Ollama model tag
#   PORT                   : Flask listen port (default 7860)
#
# The Ollama sidecar must be run separately (docker-compose handles it).
# ═══════════════════════════════════════════════════════════════

FROM python:3.11-slim AS base

# ── System dependencies ───────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    curl \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# ── Python dependencies layer ─────────────────────────────────
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ── App source ────────────────────────────────────────────────
COPY backend/ ./backend/
COPY ui/       ./ui/
COPY server.py .
COPY tests/    ./tests/

# ── Models directory (mount point) ───────────────────────────
RUN mkdir -p /models /data/chroma_db

# ── Pre-download vision model at build time ───────────────────
ARG VISION_EMBED_MODEL=nomic-ai/nomic-embed-vision-v1.5
ARG HF_CACHE_DIR=/root/.cache/huggingface
ENV HF_CACHE_DIR=${HF_CACHE_DIR}
ENV TRANSFORMERS_CACHE=${HF_CACHE_DIR}
ENV HF_HUB_DISABLE_SYMLINKS_WARNING=1

RUN python -c "\
from transformers import AutoImageProcessor, AutoModel; \
AutoImageProcessor.from_pretrained('${VISION_EMBED_MODEL}', trust_remote_code=True); \
AutoModel.from_pretrained('${VISION_EMBED_MODEL}', trust_remote_code=True); \
print('Vision model cached.');"

# ── Runtime environment defaults ──────────────────────────────
# TEXT_EMBED_MODEL_PATH must be mounted — no default baked in.
ENV TEXT_EMBED_MODEL_PATH=""
ENV VISION_EMBED_MODEL=${VISION_EMBED_MODEL}
ENV LLM_MODEL=qwen3:9b
ENV OLLAMA_HOST=http://ollama:11434
ENV CHROMA_DB_PATH=/data/chroma_db
ENV HOST=0.0.0.0
ENV PORT=7860
ENV MAX_UPLOAD_MB=100

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD curl -f http://localhost:7860/health || exit 1

ENTRYPOINT ["python", "server.py"]
