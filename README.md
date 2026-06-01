# RAG System — Complete

A full multimodal Retrieval-Augmented Generation (RAG) system with:

- **Text + Vision embeddings** using [nomic-embed-text-v2-moe](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe) (GGUF) and [nomic-embed-vision-v1.5](https://huggingface.co/nomic-ai/nomic-embed-vision-v1.5)
- **Persistent vector storage** via ChromaDB (per-document collections)
- **LLM inference** via Ollama (`qwen3:9b` by default)
- **Interactive chat UI** with session history, streaming, and collection selector — inspired by the UI_V4_1 design system
- **Multi-modal document support**: PDFs (text + embedded images), standalone images, plain text/markdown/CSV/JSON

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Requirements](#requirements)
3. [Configuration](#configuration)
4. [Project Structure](#project-structure)
5. [API Reference](#api-reference)
6. [Frontend Features](#frontend-features)
7. [Docker](#docker)
8. [Testing](#testing)
9. [Design Notes](#design-notes)

---

## Quick Start

### 1. Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10+ | 3.11 recommended |
| Ollama | [install](https://ollama.com/download) then `ollama pull qwen3:9b` |
| GGUF model | [nomic-embed-text-v2-moe.Q8_0.gguf](https://huggingface.co/nomic-ai/nomic-embed-text-v2-moe-GGUF) |
| 8 GB VRAM (GPU) | or CPU (slower) — GPU strongly recommended for the GGUF |

### 2. Clone & configure

```bash
cd "rag system complete"

# Copy and fill in the .env file
cp .env.example .env
nano .env    # set TEXT_EMBED_MODEL_PATH at minimum
```

### 3. Install dependencies

```bash
pip install -r requirements.txt

# For CUDA-accelerated llama-cpp-python (recommended):
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall
```

### 4. Start the server

**Linux / macOS:**
```bash
chmod +x start.sh
./start.sh
```

**Windows (PowerShell):**
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\start.ps1
```

**Direct (after setting env vars):**
```bash
python server.py --host 127.0.0.1 --port 7860
```

Open **http://localhost:7860** in your browser.

---

## Requirements

### Python packages (`requirements.txt`)

| Package | Purpose |
|---------|---------|
| `flask` | Web server + REST API |
| `chromadb` | Persistent vector database |
| `PyMuPDF` (fitz) | PDF text + image extraction |
| `Pillow` | Image loading and processing |
| `llama-cpp-python` | GGUF model inference for text embeddings |
| `transformers` + `torch` | HuggingFace vision embedder |
| `requests` | Ollama HTTP client |
| `numpy` | Vector operations |
| `python-dotenv` | Load `.env` configuration |

### External services

| Service | Version | Purpose |
|---------|---------|---------|
| Ollama | latest | LLM inference host |
| qwen3:9b | any | Language model for RAG answers |

---

## Configuration

All configuration is done via environment variables or the `.env` file:

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `TEXT_EMBED_MODEL_PATH` | **Yes** | — | Absolute path to the `.gguf` text embedding model |
| `VISION_EMBED_MODEL` | No | `nomic-ai/nomic-embed-vision-v1.5` | HuggingFace model ID for vision embedder (auto-downloaded) |
| `LLM_MODEL` | No | `qwen3:9b` | Ollama model tag |
| `OLLAMA_HOST` | No | `http://localhost:11434` | URL of the running Ollama instance |
| `CHROMA_DB_PATH` | No | `./data/chroma_db` | Directory for ChromaDB persistent storage |
| `HF_CACHE_DIR` | No | `~/.cache/huggingface` | Override HuggingFace cache location |
| `HOST` | No | `127.0.0.1` | Flask bind address |
| `PORT` | No | `7860` | Flask listen port |
| `MAX_UPLOAD_MB` | No | `100` | Maximum upload size in MB |

### `.env` file

```env
TEXT_EMBED_MODEL_PATH=/home/user/models/nomic-embed-text-v2-moe.Q8_0.gguf
LLM_MODEL=qwen3:9b
OLLAMA_HOST=http://localhost:11434
PORT=7860
```

---

## Project Structure

```
rag system complete/
├── backend/
│   ├── __init__.py
│   ├── embeddings.py          # TextEmbedder (GGUF) + VisionEmbedder (HF)
│   ├── document_processor.py  # PDF, image, text file → chunks
│   ├── vector_store.py        # ChromaDB wrapper, per-doc collections
│   ├── llm.py                 # Ollama HTTP client, streaming
│   └── rag_engine.py          # Ingest + query orchestration
├── ui/
│   ├── index.html             # React 17 UMD single-file app
│   └── style.css              # UI_V4_1-inspired design system
├── tests/
│   ├── __init__.py
│   └── test_rag.py            # Full test suite (pytest-compatible)
├── data/
│   └── chroma_db/             # Created automatically on first run
├── server.py                  # Flask server + API endpoints
├── requirements.txt
├── .env.example               # Copy to .env and fill in
├── start.sh                   # Linux/macOS launcher
├── start.ps1                  # Windows PowerShell launcher
├── Dockerfile
├── docker-compose.yml
└── README.md
```

### Backend Module Overview

#### `backend/embeddings.py`

```python
from backend.embeddings import get_text_embedder, get_vision_embedder

# Text embedding (nomic GGUF — 768-dim, L2-normalised)
emb = get_text_embedder()
vec = emb.embed_document("Some text to index")
q   = emb.embed_query("What is RAG?")   # adds "search_query:" prefix

# Vision embedding (nomic HF — 768-dim, L2-normalised)
from PIL import Image
vis = get_vision_embedder()
vec = vis.embed(Image.open("figure.png"))
```

Both embedders share the same 768-dimensional nomic latent space, enabling **cross-modal retrieval** (text query → image results and vice versa).

#### `backend/document_processor.py`

```python
from backend.document_processor import process_file
chunks = process_file("/path/to/file.pdf")
# Returns: List[TextChunk | ImageChunk]
# TextChunk:  .content, .source, .page, .type="text"
# ImageChunk: .image (PIL), .image_b64 (base64 PNG), .caption, .page, .type="image"
```

Supported formats: `.pdf`, `.png`, `.jpg`, `.jpeg`, `.gif`, `.bmp`, `.webp`, `.tiff`, `.txt`, `.md`, `.rst`, `.csv`, `.json`

#### `backend/vector_store.py`

```python
from backend.vector_store import VectorStore
vs = VectorStore()  # uses CHROMA_DB_PATH env var

cid   = vs.create_collection("my-doc", {"source_file": "report.pdf"})
n     = vs.add_chunks(cid, records)          # list of {id, embedding, document, metadata}
cols  = vs.list_collections()                # full metadata per collection
results = vs.query(query_emb, [cid], n_results=5)
vs.delete_collection(cid)
```

#### `backend/llm.py`

```python
from backend import llm

# Non-streaming
answer = llm.complete(query, context_chunks, stream=False)

# Streaming (generator of token strings)
for token in llm.complete(query, context_chunks, stream=True):
    print(token, end="", flush=True)

health = llm.check_health()   # {"ok": True, "models": [...]}
```

---

## API Reference

All endpoints are served by the Flask server (`server.py`).

### `GET /health`

Returns system health status.

**Response:**
```json
{
  "ok": true,
  "ollama": { "ok": true, "models": ["qwen3:9b"] },
  "text_model_path": "/path/to/model.gguf",
  "text_model_exists": true,
  "vision_model": "nomic-ai/nomic-embed-vision-v1.5",
  "chroma_db": "./data/chroma_db"
}
```

### `GET /api/collections`

List all ingested document collections.

**Response:**
```json
[
  {
    "id": "a1b2c3d4",
    "name": "report.pdf",
    "source_file": "report.pdf",
    "created_at": "2025-01-01T12:00:00",
    "text_count": 24,
    "image_count": 3,
    "chunk_count": 27
  }
]
```

### `POST /api/ingest`

Upload and ingest a file. Uses `multipart/form-data`.

**Form fields:**
| Field | Required | Description |
|-------|----------|-------------|
| `file` | Yes | File to upload |
| `collection_name` | No | Custom collection name (defaults to filename) |

**Response:**
```json
{
  "ok": true,
  "collection_id": "a1b2c3d4",
  "name": "report.pdf",
  "text_chunks": 24,
  "image_chunks": 3,
  "failed_chunks": 0
}
```

### `DELETE /api/collections/<id>`

Delete a collection and all its embeddings.

**Response:**
```json
{ "ok": true }
```

### `POST /api/query`

Query the RAG system. Supports both synchronous and SSE streaming responses.

**Request body:**
```json
{
  "question":       "What does the paper say about attention mechanisms?",
  "collection_ids": ["a1b2c3d4", "e5f6g7h8"],
  "n_results":      5,
  "model":          "qwen3:9b",
  "temperature":    0.2,
  "stream":         true
}
```

**Non-streaming response** (`stream: false`):
```json
{
  "ok": true,
  "answer": "The paper introduces...",
  "sources": [
    {
      "chunk_type": "text",
      "file": "report.pdf",
      "page": 4,
      "score": 0.92,
      "snippet": "Attention mechanisms allow..."
    }
  ]
}
```

**Streaming response** (`stream: true`) — Server-Sent Events:
```
event: sources
data: [{"chunk_type":"text","file":"report.pdf","page":4,...}]

event: token
data: "The"

event: token
data: " paper"

event: done
data: {}
```

Error event:
```
event: error
data: "Error message"
```

---

## Frontend Features

The single-page app at `/` provides:

### Chat Interface
- **Session history** — conversations saved to `localStorage`, persisted across browser refreshes
- **Session management** — create, rename, delete sessions; sessions grouped by date (Today, Yesterday, This Week, Older)
- **Session search** — filter sessions by name
- **Streaming responses** — tokens streamed in real-time with a stop button
- **Markdown rendering** — AI responses rendered with syntax-highlighted code blocks, tables, lists
- **Code copy buttons** — one-click copy on all code blocks
- **Quick actions** — example prompts on the empty chat state
- **Auto-naming** — sessions automatically named from the first message

### Knowledge Base Panel
- **Drag & drop upload** — drag files directly onto the panel
- **Multi-file upload** — upload and ingest multiple files
- **Ingest progress** — per-file status with success/error feedback
- **Collection cards** — checkbox-select which collections to include in queries
- **Collection metadata** — shows file name, text/image chunk counts, ingestion date
- **Delete collections** — remove collections with a single click
- **Select all / none** — bulk selection controls

### Collection Selector (Chat Input)
- **Chip strip** above the text input shows selected collections
- **Toggle** individual collection chips to include/exclude from the next query
- **Sources panel** — expandable accordion below AI responses showing retrieved chunks with page numbers, relevance scores, image thumbnails

---

## Docker

### Build and run with Docker Compose

```bash
# 1. Set your GGUF path
cp .env.example .env
# Edit .env: set GGUF_HOST_DIR and GGUF_FILENAME
# e.g.:
#   GGUF_HOST_DIR=/home/user/models
#   GGUF_FILENAME=nomic-embed-text-v2-moe.Q8_0.gguf

# 2. Build and start
docker-compose up --build

# Open http://localhost:7860
```

The Docker setup:
- Starts an **Ollama sidecar** container that automatically pulls `qwen3:9b`
- Builds the RAG app image and downloads the vision model at build time
- Mounts your GGUF file from the host into `/models/`
- Persists ChromaDB data between restarts via a named volume

### GPU support in Docker

GPU passthrough requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html):

```bash
# Verify GPU access inside container
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi
```

The `docker-compose.yml` includes the `deploy.resources.reservations` block for GPU allocation.

### Manual Docker build

```bash
docker build \
  --build-arg VISION_EMBED_MODEL=nomic-ai/nomic-embed-vision-v1.5 \
  -t rag-system .

docker run -p 7860:7860 \
  -v /path/to/models:/models \
  -v rag_chroma:/data/chroma_db \
  -e TEXT_EMBED_MODEL_PATH=/models/nomic-embed-text-v2-moe.Q8_0.gguf \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  rag-system
```

---

## Testing

```bash
# Run all tests (verbose)
pytest tests/test_rag.py -v

# Run standalone (no pytest required)
python tests/test_rag.py

# Point to a different test PDF
TEST_PDF=/path/to/test.pdf pytest tests/test_rag.py -v
```

### Test coverage

| Test | Description |
|------|-------------|
| `TestDocumentProcessor` | Parses test PDF, validates text + image chunks |
| `TestTextEmbedder` | Loads GGUF, checks vector shape + L2 normalisation |
| `TestVisionEmbedder` | Loads HF model, embeds synthetic + real page images |
| `TestVectorStore` | Create / add / query / delete ChromaDB collections |
| `TestLLMClient` | Ollama health check + non-streaming completion |
| `TestEndToEnd` | Full pipeline: ingest PDF → retrieve → LLM answer |

Tests that require models or services that are unavailable are **automatically skipped** rather than failing, so the suite can run in CI without GPU or Ollama.

---

## Design Notes

### Embedding Dimensions

Both the text GGUF and the vision HuggingFace model produce **768-dimensional L2-normalised vectors** in the same nomic latent space. This means:
- A text query can retrieve relevant **image** chunks ("show me the architecture diagram")
- An image can retrieve **text** chunks that describe it
- All chunks from a single document share one ChromaDB collection

### Collection Architecture

Each ingested document gets its own named ChromaDB collection. The collection stores:
- Text chunks with `{content, page, chunk_index, chunk_type="text"}` metadata
- Image chunks with `{image_b64, caption, page, chunk_type="image"}` metadata

The user selects which collections to include per query — no cross-contamination between documents unless explicitly selected.

### Streaming Protocol (SSE)

```
POST /api/query  { stream: true }

→ event: sources   // retrieval results (sent before LLM starts)
→ event: token     // one per LLM output token
→ event: done      // signals end of stream
→ event: error     // only on failure
```

The frontend consumes this with a native `EventSource` (or `fetch` + `ReadableStream`) and `AbortController` for the stop button.

### Chat History

Chat sessions are stored entirely in `localStorage` under the keys:
- `rag_sessions` — array of `{id, name, createdAt, messages: [...]}`
- `rag_active_session` — id of the currently open session

Sessions survive browser refreshes, tab closes, and server restarts.
