"""
RAG engine — orchestrates ingest, embed, store, retrieve, and generate.

All heavy singletons (embedders, vector store) are lazy-loaded once and
reused across requests.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Iterator

from backend.document_processor import (
    Chunk, ImageChunk, TextChunk, process_file, ALLOWED_EXTENSIONS,
)
from backend.embeddings import get_text_embedder, get_vision_embedder
from backend.vector_store import VectorStore
from backend import llm as llm_module

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv(
    "CHROMA_DB_PATH",
    str(Path(__file__).parent.parent / "data" / "chroma_db"),
)

# ── Singletons ────────────────────────────────────────────────────────────────
_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore(persist_dir=CHROMA_PATH)
    return _store


# ─────────────────────────────────────────────────────────────────────────────
# Ingest pipeline
# ─────────────────────────────────────────────────────────────────────────────

def ingest_file(
    file_path: str | Path,
    collection_name: str | None = None,
) -> dict:
    """
    Full ingest pipeline for a single file:
      1. Parse → chunks
      2. Embed each chunk (text or vision embedder)
      3. Store in a new named collection

    Returns a summary dict including the new collection_id.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    name = collection_name or file_path.stem

    # ── 1. Parse ──────────────────────────────────────────────────────────
    logger.info("Parsing %s …", file_path.name)
    chunks: list[Chunk] = process_file(file_path)
    if not chunks:
        raise ValueError(f"No content extracted from {file_path.name}")

    # ── 2. Create collection ───────────────────────────────────────────────
    store = get_store()
    cid   = store.create_collection(
        name=name,
        metadata={"source_file": file_path.name},
    )

    # ── 3. Embed + pack ───────────────────────────────────────────────────
    logger.info("Embedding %d chunks …", len(chunks))
    text_emb   = get_text_embedder()
    vision_emb = get_vision_embedder()

    records:   list[dict] = []
    n_text     = 0
    n_image    = 0
    n_error    = 0

    for chunk in chunks:
        try:
            rec = _embed_chunk(chunk, text_emb, vision_emb)
            records.append(rec)
            if chunk.type == "text":
                n_text += 1
            else:
                n_image += 1
        except Exception as exc:
            logger.warning("Embedding failed for chunk (type=%s): %s", chunk.type, exc)
            n_error += 1

    if not records:
        store.delete_collection(cid)
        raise RuntimeError("All chunks failed to embed – collection not created.")

    # ── 4. Store ──────────────────────────────────────────────────────────
    store.add_chunks(cid, records)

    return {
        "ok":            True,
        "collection_id": cid,
        "name":          name,
        "source_file":   file_path.name,
        "text_chunks":   n_text,
        "image_chunks":  n_image,
        "failed_chunks": n_error,
    }


def _embed_chunk(chunk: Chunk, text_emb, vision_emb) -> dict:
    chunk_id = uuid.uuid4().hex

    if chunk.type == "text":
        assert isinstance(chunk, TextChunk)
        embedding = text_emb.embed_document(chunk.content)
        document  = chunk.content
        meta: dict = {
            "chunk_type": "text",
            "file":       chunk.source,
            "page":       chunk.page,
            **{k: v for k, v in chunk.metadata.items()
               if isinstance(v, (str, int, float, bool))},
        }

    else:
        assert isinstance(chunk, ImageChunk)
        embedding = vision_emb.embed(chunk.image)
        document  = chunk.caption
        meta = {
            "chunk_type": "image",
            "file":       chunk.source,
            "page":       chunk.page,
            "image_b64":  chunk.image_b64,
            "caption":    chunk.caption,
            **{k: v for k, v in chunk.metadata.items()
               if isinstance(v, (str, int, float, bool))
               and k not in ("image_b64",)},
        }

    return {
        "id":        chunk_id,
        "embedding": embedding,
        "document":  document,
        "metadata":  meta,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Query pipeline
# ─────────────────────────────────────────────────────────────────────────────

def query(
    question:       str,
    collection_ids: list[str],
    n_results:      int   = 5,
    model:          str   = "",
    temperature:    float = 0.2,
    stream:         bool  = False,
) -> "dict | Iterator[str]":
    """
    Full RAG query:
      1. Embed question with text embedder
      2. Retrieve top-k chunks from selected collections
      3. Generate LLM response with context injection

    stream=True  → returns a Generator[str, None, None]
    stream=False → returns {'answer': str, 'sources': [...]}
    """
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not collection_ids:
        raise ValueError("At least one collection must be selected.")

    model = model or os.getenv("LLM_MODEL", "qwen3:9b")

    # ── 1. Embed query ──────────────────────────────────────────────────────
    text_emb        = get_text_embedder()
    query_embedding = text_emb.embed_query(question)

    # ── 2. Retrieve ─────────────────────────────────────────────────────────
    store   = get_store()
    results = store.query(
        query_embedding = query_embedding,
        collection_ids  = collection_ids,
        n_results       = n_results,
    )
    logger.info("Retrieved %d chunks from %d collections.", len(results), len(collection_ids))

    # ── 3. Generate ─────────────────────────────────────────────────────────
    if stream:
        return llm_module.complete(
            query          = question,
            context_chunks = results,
            model          = model,
            temperature    = temperature,
            stream         = True,
        )

    answer = llm_module.complete(
        query          = question,
        context_chunks = results,
        model          = model,
        temperature    = temperature,
        stream         = False,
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
            "image_b64":  meta.get("image_b64",  "") if meta.get("chunk_type") == "image" else "",
            "caption":    meta.get("caption",    ""),
        })

    return {"answer": answer, "sources": sources}


# ─────────────────────────────────────────────────────────────────────────────
# Collection management pass-throughs
# ─────────────────────────────────────────────────────────────────────────────

def list_collections() -> list[dict]:
    return get_store().list_collections()


def delete_collection(collection_id: str) -> bool:
    return get_store().delete_collection(collection_id)
