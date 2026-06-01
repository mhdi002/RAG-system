"""
ChromaDB-backed persistent vector store for the RAG system.
... (docstring unchanged)
"""

from __future__ import annotations

import datetime
import logging
import os
import uuid
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv(
    "CHROMA_DB_PATH",
    str(Path(__file__).parent.parent / "data" / "chroma_db"),
)

_COLLECTION_PREFIX = "rag_"


class VectorStore:
    """Persistent ChromaDB wrapper with per-document collection management."""

    def __init__(self, persist_dir: str = CHROMA_PATH):
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        logger.info("VectorStore initialised at %s", persist_dir)

    # ── Collection lifecycle ───────────────────────────────────────────────

    def create_collection(self, name: str, metadata: dict | None = None) -> str:
        """
        Create a new named collection.
        Returns the short 8-char collection ID used by all other methods.
        """
        cid        = uuid.uuid4().hex[:8]
        chroma_key = f"{_COLLECTION_PREFIX}{cid}"
        now        = datetime.datetime.utcnow().isoformat()

        meta: dict[str, Any] = {
            "collection_id":   cid,
            "collection_name": name,
            "created_at":      now,
            "updated_at":      now,
            "doc_count":       0,
            "text_count":      0,
            "image_count":     0,
            "source_file":     (metadata or {}).get("source_file", ""),
        }
        if metadata:
            meta.update({k: v for k, v in metadata.items() if k not in meta})

        self._client.create_collection(name=chroma_key, metadata=meta)
        logger.info("Created collection '%s' (id=%s)", name, cid)
        return cid

    def list_collections(self) -> list[dict]:
        """Return all RAG collections sorted newest-first."""
        result: list[dict] = []
        # FIX: ChromaDB 0.6.0 returns collection names, not objects
        for name in self._client.list_collections():
            if not name.startswith(_COLLECTION_PREFIX):
                continue
            col = self._client.get_collection(name)
            meta = col.metadata or {}
            try:
                chunk_count = col.count()
            except Exception:
                chunk_count = 0
            result.append({
                "id":          meta.get("collection_id", name),
                "name":        meta.get("collection_name", name),
                "source_file": meta.get("source_file",     ""),
                "created_at":  meta.get("created_at",      ""),
                "updated_at":  meta.get("updated_at",      ""),
                "text_count":  meta.get("text_count",       0),
                "image_count": meta.get("image_count",      0),
                "chunk_count": chunk_count,
            })
        result.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return result

    def get_collection(self, collection_id: str) -> chromadb.Collection | None:
        """Get raw ChromaDB collection object by our short ID."""
        try:
            return self._client.get_collection(f"{_COLLECTION_PREFIX}{collection_id}")
        except Exception:
            return None

    def delete_collection(self, collection_id: str) -> bool:
        """Delete a collection and all its embeddings. Returns True on success."""
        chroma_key = f"{_COLLECTION_PREFIX}{collection_id}"
        try:
            self._client.delete_collection(chroma_key)
            logger.info("Deleted collection id=%s", collection_id)
            return True
        except Exception as exc:
            logger.warning("Delete failed for id=%s: %s", collection_id, exc)
            return False

    # ── Data write ────────────────────────────────────────────────────────────

    def add_chunks(self, collection_id: str, chunks: list[dict]) -> int:
        """
        Add pre-embedded chunks to a collection.

        Each `chunk` dict must have:
            id         : str
            embedding  : list[float]
            document   : str   (text representation, stored for display / context)
            metadata   : dict  (must include "chunk_type": "text"|"image")
        """
        col = self.get_collection(collection_id)
        if col is None:
            raise ValueError(f"Collection '{collection_id}' does not exist.")

        col.add(
            ids        = [c["id"]        for c in chunks],
            embeddings = [c["embedding"] for c in chunks],
            documents  = [c["document"]  for c in chunks],
            metadatas  = [c["metadata"]  for c in chunks],
        )

        n_text  = sum(1 for c in chunks if c["metadata"].get("chunk_type") == "text")
        n_image = sum(1 for c in chunks if c["metadata"].get("chunk_type") == "image")

        # Update running totals in collection metadata
        old = col.metadata or {}
        col.modify(metadata={
            **old,
            "updated_at":  datetime.datetime.utcnow().isoformat(),
            "doc_count":   old.get("doc_count",   0) + len(chunks),
            "text_count":  old.get("text_count",  0) + n_text,
            "image_count": old.get("image_count", 0) + n_image,
        })

        logger.info(
            "Added %d chunks to %s (%d text, %d image)",
            len(chunks), collection_id, n_text, n_image,
        )
        return len(chunks)

    # ── Data read ─────────────────────────────────────────────────────────────

    def query(
        self,
        query_embedding: list[float],
        collection_ids:  list[str],
        n_results:       int = 5,
        where:           dict | None = None,
    ) -> list[dict]:
        """
        Query across multiple collections.

        Results from all collections are merged and re-ranked by cosine
        distance (lower = more similar), then trimmed to `n_results`.
        """
        all_results: list[dict] = []

        for cid in collection_ids:
            col = self.get_collection(cid)
            if col is None:
                logger.warning("Collection %s not found – skipping.", cid)
                continue
            try:
                total = col.count()
                if total == 0:
                    continue
                k   = min(n_results, total)
                res = col.query(
                    query_embeddings=[query_embedding],
                    n_results=k,
                    where=where,
                    include=["documents", "metadatas", "distances"],
                )
                for i, doc_id in enumerate(res["ids"][0]):
                    all_results.append({
                        "id":            doc_id,
                        "document":      res["documents"][0][i],
                        "metadata":      res["metadatas"][0][i],
                        "distance":      res["distances"][0][i],
                        "collection_id": cid,
                    })
            except Exception as exc:
                logger.error("Query error on collection %s: %s", cid, exc)

        all_results.sort(key=lambda x: x["distance"])
        return all_results[:n_results]