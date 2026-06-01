#!/usr/bin/env bash
# ════════════════════════════════════════════════════════════════════════
#  RAG System — Start Script (Linux / macOS)
#
#  ▸ Edit the CONFIG section below, then run:
#        chmod +x start.sh && ./start.sh
#
#  All values can also be overridden by environment variables before
#  calling this script, e.g.:
#        TEXT_EMBED_MODEL_PATH=/my/path/model.gguf ./start.sh
# ════════════════════════════════════════════════════════════════════════
set -e

# ════════════════════════════════════════════════════════════════════════
#  CONFIG — EDIT THESE
# ════════════════════════════════════════════════════════════════════════

# Full path to your nomic-embed-text-v2-moe GGUF file
TEXT_EMBED_MODEL_PATH="${TEXT_EMBED_MODEL_PATH:-/home/user/Downloads/nomic-embed-text-v2-moe.Q8_0.gguf}"

# HuggingFace model id for the vision embedder (downloads automatically)
VISION_EMBED_MODEL="${VISION_EMBED_MODEL:-nomic-ai/nomic-embed-vision-v1.5}"

# Ollama model tag — must be pulled first:  ollama pull qwen3:9b
LLM_MODEL="${LLM_MODEL:-qwen3:9b}"

# Where Ollama is running
OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"

# ChromaDB persistent storage directory
CHROMA_DB_PATH="${CHROMA_DB_PATH:-$(dirname "$0")/data/chroma_db}"

# Optional: HuggingFace cache directory (empty = HF default ~/.cache/huggingface)
HF_CACHE_DIR="${HF_CACHE_DIR:-}"

# Server address and port
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"

# Max upload size in MB
MAX_UPLOAD_MB="${MAX_UPLOAD_MB:-100}"

# Python executable (override if needed, e.g. "python3.11")
PYTHON="${PYTHON:-python3}"

# ════════════════════════════════════════════════════════════════════════
#  VALIDATION
# ════════════════════════════════════════════════════════════════════════

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ""
echo "══════════════════════════════════════════"
echo "  RAG System — Starting"
echo "══════════════════════════════════════════"

if [[ -z "$TEXT_EMBED_MODEL_PATH" ]]; then
  echo "❌  ERROR: TEXT_EMBED_MODEL_PATH is not set."
  echo "    Edit start.sh and set TEXT_EMBED_MODEL_PATH to your GGUF file."
  exit 1
fi

if [[ ! -f "$TEXT_EMBED_MODEL_PATH" ]]; then
  echo "❌  ERROR: GGUF file not found: $TEXT_EMBED_MODEL_PATH"
  echo "    Make sure the path is correct and the file exists."
  exit 1
fi

echo "✅  Text embed model : $TEXT_EMBED_MODEL_PATH"
echo "    Vision model      : $VISION_EMBED_MODEL"
echo "    LLM model         : $LLM_MODEL  (via Ollama at $OLLAMA_HOST)"
echo "    ChromaDB path     : $CHROMA_DB_PATH"
echo "    Server            : http://$HOST:$PORT"
echo ""

# ── Create data dir ───────────────────────────────────────────────────
mkdir -p "$CHROMA_DB_PATH"

# ── Check Ollama ──────────────────────────────────────────────────────
echo "🔍  Checking Ollama…"
if curl -sf "$OLLAMA_HOST/api/tags" > /dev/null 2>&1; then
  echo "✅  Ollama reachable at $OLLAMA_HOST"
  # Check if model is pulled
  if ! curl -sf "$OLLAMA_HOST/api/tags" | grep -q "$LLM_MODEL"; then
    echo "⚠   Model '$LLM_MODEL' not found locally — pulling now…"
    ollama pull "$LLM_MODEL"
  else
    echo "✅  Model '$LLM_MODEL' is available"
  fi
else
  echo "⚠   Ollama not reachable at $OLLAMA_HOST"
  echo "    Start Ollama with:  ollama serve"
  echo "    Then pull model:    ollama pull $LLM_MODEL"
  echo "    Continuing — server will retry Ollama per-request."
fi

# ── Export env vars ───────────────────────────────────────────────────
export TEXT_EMBED_MODEL_PATH
export VISION_EMBED_MODEL
export LLM_MODEL
export OLLAMA_HOST
export CHROMA_DB_PATH
export HF_CACHE_DIR
export HOST
export PORT
export MAX_UPLOAD_MB

# ── Check Python dependencies ─────────────────────────────────────────
echo ""
echo "🔍  Checking Python dependencies…"
cd "$SCRIPT_DIR"
if ! "$PYTHON" -c "import flask, chromadb, PIL, fitz, transformers, llama_cpp, numpy" 2>/dev/null; then
  echo "📦  Installing missing dependencies…"
  "$PYTHON" -m pip install -r requirements.txt
fi
echo "✅  Dependencies OK"

# ── Launch server ─────────────────────────────────────────────────────
echo ""
echo "🚀  Launching RAG server at http://$HOST:$PORT …"
echo "    Press Ctrl+C to stop."
echo ""
"$PYTHON" server.py --host "$HOST" --port "$PORT"
