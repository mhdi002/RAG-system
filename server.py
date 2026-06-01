"""
Flask server — serves the UI and all RAG API endpoints.

Endpoints:
  GET  /                     → index.html
  GET  /<path>               → static files
  GET  /health               → Ollama + env health check
  GET  /api/collections      → list all ingested collections
  DELETE /api/collections/<id> → delete a collection
  POST /api/ingest           → upload & ingest a file (multipart/form-data)
  POST /api/query            → RAG query (JSON body, SSE streaming)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path

# Load .env file if present (must come before other imports that read env vars)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass  # python-dotenv not installed; environment variables must be set manually

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

import backend.rag_engine as rag
from backend.document_processor import ALLOWED_EXTENSIONS
from backend import llm as llm_module

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("rag.server")

# ── App setup ─────────────────────────────────────────────────────────────────
UI_DIR = Path(__file__).parent / "ui"
app    = Flask(__name__, static_folder=str(UI_DIR))

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ─────────────────────────────────────────────────────────────────────────────
# Static / UI
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(UI_DIR, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(UI_DIR, filename)


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    ollama = llm_module.check_health()
    text_model_path  = os.getenv("TEXT_EMBED_MODEL_PATH",  "")
    vision_model     = os.getenv("VISION_EMBED_MODEL",     "nomic-ai/nomic-embed-vision-v1.5")
    text_model_ok    = bool(text_model_path and Path(text_model_path).exists())

    return jsonify({
        "ok":               ollama["ok"] and text_model_ok,
        "ollama":           ollama,
        "text_embed_model": {
            "path":  text_model_path or "<NOT SET>",
            "found": text_model_ok,
        },
        "vision_embed_model": vision_model,
        "llm_model":        os.getenv("LLM_MODEL", "qwen3:9b"),
        "chroma_path":      os.getenv("CHROMA_DB_PATH", "data/chroma_db"),
    })


# ─────────────────────────────────────────────────────────────────────────────
# Collections
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/collections", methods=["GET"])
def list_collections():
    try:
        cols = rag.list_collections()
        return jsonify({"ok": True, "collections": cols})
    except Exception as exc:
        logger.exception("list_collections error")
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/collections/<collection_id>", methods=["DELETE"])
def delete_collection(collection_id: str):
    try:
        ok = rag.delete_collection(collection_id)
        return jsonify({"ok": ok})
    except Exception as exc:
        logger.exception("delete_collection error")
        return jsonify({"ok": False, "error": str(exc)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Ingest
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/ingest", methods=["POST"])
def ingest():
    """
    Accepts multipart/form-data with:
      file             : the uploaded file
      collection_name  : (optional) human name for the collection
    """
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded."}), 400

    upload = request.files["file"]
    if not upload.filename:
        return jsonify({"ok": False, "error": "Empty filename."}), 400

    ext = Path(upload.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({
            "ok":    False,
            "error": f"Unsupported file type '{ext}'. "
                     f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        }), 415

    collection_name = request.form.get("collection_name", "").strip() or None

    # Save to a temp file (we can't pass a stream directly to PyMuPDF)
    tmp_path = None
    try:
        suffix = ext if ext else ".bin"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            upload.save(tmp)
            tmp_path = tmp.name

        result = rag.ingest_file(tmp_path, collection_name=collection_name or upload.filename)
        # Patch in the original filename
        result["source_file"] = upload.filename
        return jsonify(result)

    except (ValueError, FileNotFoundError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Ingest error for '%s'", upload.filename)
        return jsonify({"ok": False, "error": str(exc)}), 500
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# Query  (supports Server-Sent Events streaming)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/api/query", methods=["POST"])
def query_rag():
    """
    JSON body:
      question        : str          (required)
      collection_ids  : list[str]    (required — IDs of collections to search)
      n_results       : int          (optional, default 5)
      model           : str          (optional, default from LLM_MODEL env)
      temperature     : float        (optional, default 0.2)
      stream          : bool         (optional, default false)
    """
    body = request.get_json(force=True, silent=True) or {}

    question       = (body.get("question") or "").strip()
    collection_ids = body.get("collection_ids") or []
    n_results      = int(body.get("n_results",   5))
    model          = body.get("model",        "").strip()
    temperature    = float(body.get("temperature", 0.2))
    do_stream      = bool(body.get("stream",       False))

    if not question:
        return jsonify({"ok": False, "error": "question is required."}), 400
    if not collection_ids:
        return jsonify({"ok": False, "error": "collection_ids must not be empty."}), 400

    # ── Non-streaming ───────────────────────────────────────────────────────
    if not do_stream:
        try:
            result = rag.query(
                question       = question,
                collection_ids = collection_ids,
                n_results      = n_results,
                model          = model,
                temperature    = temperature,
                stream         = False,
            )
            return jsonify({"ok": True, **result})
        except (ValueError, RuntimeError, TimeoutError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            logger.exception("Query error")
            return jsonify({"ok": False, "error": str(exc)}), 500

    # ── Streaming (SSE) ─────────────────────────────────────────────────────
    def _sse_generator():
        try:
            # First: retrieve sources (non-streaming retrieval)
            from backend.embeddings import get_text_embedder
            from backend.vector_store import VectorStore
            store           = rag.get_store()
            text_emb        = get_text_embedder()
            query_embedding = text_emb.embed_query(question)
            results         = store.query(
                query_embedding = query_embedding,
                collection_ids  = collection_ids,
                n_results       = n_results,
            )

            sources = []
            for r in results:
                meta = r.get("metadata", {})
                sources.append({
                    "chunk_type": meta.get("chunk_type", "text"),
                    "file":       meta.get("file",       ""),
                    "page":       meta.get("page",       0),
                    "score":      round(1 - r.get("distance", 1), 4),
                    "snippet":    r.get("document", "")[:180],
                    "image_b64":  meta.get("image_b64",  "")
                                  if meta.get("chunk_type") == "image" else "",
                    "caption":    meta.get("caption",    ""),
                })

            # Send sources event first
            yield f"event: sources\ndata: {json.dumps(sources)}\n\n"

            # Then stream tokens
            token_gen = llm_module.complete(
                query          = question,
                context_chunks = results,
                model          = model or os.getenv("LLM_MODEL", "qwen3:9b"),
                temperature    = temperature,
                stream         = True,
            )
            for token in token_gen:
                yield f"event: token\ndata: {json.dumps(token)}\n\n"

            yield "event: done\ndata: {}\n\n"

        except Exception as exc:
            logger.exception("SSE stream error")
            yield f"event: error\ndata: {json.dumps(str(exc))}\n\n"

    return Response(
        stream_with_context(_sse_generator()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":  "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────────────────────────────────────────
# Entry-point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    import argparse

    parser = argparse.ArgumentParser(description="RAG System server")
    parser.add_argument("--host",       default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", "-p", type=int, default=int(os.getenv("PORT", "7860")))
    parser.add_argument("--debug",      action="store_true")
    args = parser.parse_args()

    logger.info("RAG server starting at http://%s:%d", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
