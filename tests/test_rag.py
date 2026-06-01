"""
Complete RAG system test suite.

Tests:
  1. Document processor — PDF with text + images (2604.21921v1.pdf)
  2. Text embedder      — embed_document / embed_query, shape + normalisation
  3. Vision embedder    — embed image, shape + normalisation
  4. Vector store       — create, add, query, delete
  5. LLM client         — health check + non-streaming completion
  6. End-to-end RAG     — ingest → query → answer

Run:
    pytest tests/test_rag.py -v
    # or standalone:
    python tests/test_rag.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
import unittest
from pathlib import Path

# ── Ensure project root on sys.path ──────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

# ── Test assets ──────────────────────────────────────────────────────────────
TEST_PDF = Path(os.getenv("TEST_PDF", ""))


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class _Result:
    def __init__(self, name: str):
        self.name    = name
        self.passed  = 0
        self.failed  = 0
        self.skipped = 0
        self.details: list[str] = []

    def ok(self, msg: str):
        self.passed += 1
        self.details.append(f"  ✅  {msg}")

    def fail(self, msg: str):
        self.failed += 1
        self.details.append(f"  ❌  {msg}")

    def skip(self, msg: str):
        self.skipped += 1
        self.details.append(f"  ⏭   {msg}")

    def summary(self) -> str:
        status = "PASS" if self.failed == 0 else "FAIL"
        return (
            f"[{status}] {self.name}  "
            f"(✅ {self.passed}  ❌ {self.failed}  ⏭ {self.skipped})"
        )


def _assert_vec(vec, label: str, r: _Result):
    if not isinstance(vec, list) or len(vec) == 0:
        r.fail(f"{label}: expected non-empty list, got {type(vec)}")
        return False
    dim = len(vec)
    r.ok(f"{label}: dim={dim}")
    # Check L2 norm ≈ 1
    import math
    norm = math.sqrt(sum(x * x for x in vec))
    if abs(norm - 1.0) < 0.05:
        r.ok(f"{label}: L2 norm={norm:.4f} (≈1)")
    else:
        r.fail(f"{label}: L2 norm={norm:.4f} (expected ≈1)")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — Document processor
# ─────────────────────────────────────────────────────────────────────────────

def test_document_processor() -> _Result:
    r = _Result("Document Processor")

    if not TEST_PDF.exists():
        r.skip(f"Test PDF not found at {TEST_PDF} (set TEST_PDF env var)")
        return r

    try:
        from backend.document_processor import process_file, TextChunk, ImageChunk
        t0 = time.time()
        chunks = process_file(TEST_PDF)
        elapsed = time.time() - t0

        if not chunks:
            r.fail("process_file returned 0 chunks")
            return r

        n_text  = sum(1 for c in chunks if c.type == "text")
        n_image = sum(1 for c in chunks if c.type == "image")
        r.ok(f"Parsed PDF in {elapsed:.2f}s → {len(chunks)} chunks ({n_text} text, {n_image} image)")

        # Text chunk checks
        if n_text > 0:
            tc = next(c for c in chunks if c.type == "text")
            assert isinstance(tc, TextChunk), "expected TextChunk"
            assert tc.content.strip(), "TextChunk content is empty"
            assert tc.source, "TextChunk source is empty"
            assert tc.page >= 1, "TextChunk page < 1"
            r.ok(f"TextChunk sample: page={tc.page}, len={len(tc.content)} chars")
        else:
            r.skip("No text chunks extracted — PDF may be image-only")

        # Image chunk checks
        if n_image > 0:
            ic = next(c for c in chunks if c.type == "image")
            assert isinstance(ic, ImageChunk), "expected ImageChunk"
            assert ic.image is not None, "ImageChunk.image is None"
            assert ic.image_b64, "ImageChunk.image_b64 is empty"
            assert ic.image.width >= 64 and ic.image.height >= 64
            r.ok(f"ImageChunk sample: page={ic.page}, size={ic.image.width}×{ic.image.height}")
        else:
            r.skip("No image chunks extracted from PDF")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")

    return r


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — Text Embedder
# ─────────────────────────────────────────────────────────────────────────────

def test_text_embedder() -> _Result:
    r = _Result("Text Embedder (nomic-embed-text GGUF)")

    model_path = os.getenv("TEXT_EMBED_MODEL_PATH", "")
    if not model_path or not Path(model_path).exists():
        r.skip(f"TEXT_EMBED_MODEL_PATH not set or not found ({model_path!r})")
        return r

    try:
        from backend.embeddings import TextEmbedder
        t0  = time.time()
        emb = TextEmbedder(model_path=model_path)
        r.ok(f"Loaded in {time.time()-t0:.2f}s")

        # embed_document
        t0  = time.time()
        vec = emb.embed_document("Retrieval-augmented generation improves LLM accuracy.")
        r.ok(f"embed_document: {time.time()-t0:.2f}s")
        _assert_vec(vec, "embed_document", r)

        # embed_query
        t0  = time.time()
        q   = emb.embed_query("What is RAG?")
        r.ok(f"embed_query: {time.time()-t0:.2f}s")
        _assert_vec(q, "embed_query", r)

        # Different texts → different vectors
        v2 = emb.embed_document("The capital of France is Paris.")
        if vec != v2:
            r.ok("Different texts produce different vectors")
        else:
            r.fail("Two different texts produced identical vectors")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")

    return r


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — Vision Embedder
# ─────────────────────────────────────────────────────────────────────────────

def test_vision_embedder() -> _Result:
    r = _Result("Vision Embedder (nomic-embed-vision-v1.5)")

    try:
        from backend.embeddings import VisionEmbedder
        import io
        from PIL import Image

        t0  = time.time()
        emb = VisionEmbedder()
        r.ok(f"Loaded in {time.time()-t0:.2f}s")

        # Create a synthetic test image
        img = Image.new("RGB", (224, 224), color=(120, 60, 200))

        t0  = time.time()
        vec = emb.embed(img)
        r.ok(f"embed (synthetic image): {time.time()-t0:.2f}s")
        _assert_vec(vec, "vision embed", r)

        # If test PDF exists, embed a real page image
        if TEST_PDF.exists():
            try:
                import fitz
                doc  = fitz.open(str(TEST_PDF))
                page = doc[0]
                pix  = page.get_pixmap(dpi=96)
                img2 = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                doc.close()
                t0   = time.time()
                vec2 = emb.embed(img2)
                r.ok(f"embed (real PDF page): {time.time()-t0:.2f}s, dim={len(vec2)}")
            except Exception as exc:
                r.skip(f"Real page embed skipped: {exc}")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")

    return r


# ─────────────────────────────────────────────────────────────────────────────
# Test 4 — Vector Store
# ─────────────────────────────────────────────────────────────────────────────

def test_vector_store() -> _Result:
    r = _Result("Vector Store (ChromaDB)")
    import tempfile, shutil

    tmp_dir = tempfile.mkdtemp(prefix="rag_test_chroma_")
    try:
        from backend.vector_store import VectorStore

        vs = VectorStore(persist_dir=tmp_dir)
        r.ok("Initialised VectorStore")

        # Create
        cid = vs.create_collection("test-col", {"source_file": "test.pdf"})
        r.ok(f"Created collection id={cid}")

        # List
        cols = vs.list_collections()
        assert any(c["id"] == cid for c in cols), "collection not in list"
        r.ok("list_collections includes new collection")

        # Add chunks (with fake 4-dim embeddings for speed)
        DIM = 4
        records = [
            {
                "id":        f"chunk-{i}",
                "embedding": [float(i % 4 == j) for j in range(DIM)],
                "document":  f"This is test chunk {i}.",
                "metadata":  {"chunk_type": "text", "file": "test.pdf", "page": i + 1},
            }
            for i in range(5)
        ]
        n = vs.add_chunks(cid, records)
        assert n == 5
        r.ok(f"add_chunks: added {n} records")

        # Query
        q_emb = [1.0, 0.0, 0.0, 0.0]
        results = vs.query(query_embedding=q_emb, collection_ids=[cid], n_results=3)
        assert len(results) > 0, "no results returned"
        assert all("distance" in res for res in results), "missing distance"
        r.ok(f"query: returned {len(results)} results")

        # Top result should be chunk-0 (exact match with [1,0,0,0])
        top = results[0]
        assert top["distance"] < 0.1, f"top distance too high: {top['distance']}"
        r.ok(f"Top result distance={top['distance']:.4f} (< 0.1 ✓)")

        # Delete
        ok = vs.delete_collection(cid)
        assert ok
        assert not any(c["id"] == cid for c in vs.list_collections())
        r.ok("delete_collection succeeded")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return r


# ─────────────────────────────────────────────────────────────────────────────
# Test 5 — LLM Client
# ─────────────────────────────────────────────────────────────────────────────

def test_llm_client() -> _Result:
    r = _Result("LLM Client (Ollama / qwen3:9b)")

    try:
        from backend import llm as llm_module

        health = llm_module.check_health()
        if not health["ok"]:
            r.skip(f"Ollama not reachable: {health.get('error', 'unknown')}")
            return r
        r.ok(f"Ollama healthy. Available models: {health['models']}")

        model = os.getenv("LLM_MODEL", "qwen3:9b")
        if model not in health["models"]:
            r.skip(
                f"Model '{model}' not pulled yet. "
                f"Run: ollama pull {model}"
            )
            return r

        # Non-streaming completion with minimal context
        t0 = time.time()
        answer = llm_module.complete(
            query          = "Reply with exactly: 'RAG test OK'",
            context_chunks = [],
            model          = model,
            temperature    = 0.0,
            stream         = False,
        )
        elapsed = time.time() - t0
        assert isinstance(answer, str) and len(answer) > 0
        r.ok(f"Non-streaming complete in {elapsed:.2f}s → {answer[:80]!r}")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")

    return r


# ─────────────────────────────────────────────────────────────────────────────
# Test 6 — End-to-end RAG (ingest → query)
# ─────────────────────────────────────────────────────────────────────────────

def test_end_to_end() -> _Result:
    r = _Result("End-to-End RAG (ingest → query)")

    model_path = os.getenv("TEXT_EMBED_MODEL_PATH", "")
    if not model_path or not Path(model_path).exists():
        r.skip("TEXT_EMBED_MODEL_PATH not set — skipping E2E test")
        return r
    if not TEST_PDF.exists():
        r.skip(f"Test PDF not found: {TEST_PDF}")
        return r

    import shutil, tempfile
    tmp_dir = tempfile.mkdtemp(prefix="rag_e2e_")
    old_chroma = os.environ.get("CHROMA_DB_PATH")

    try:
        # Point RAG engine to isolated temp store
        os.environ["CHROMA_DB_PATH"] = tmp_dir

        # Reset singletons so they pick up the new path
        import backend.rag_engine as rag
        rag._store = None

        from backend import llm as llm_module

        # ── Ingest ────────────────────────────────────────────────
        t0     = time.time()
        result = rag.ingest_file(TEST_PDF, collection_name="test_e2e")
        elapsed = time.time() - t0

        assert result["ok"], f"Ingest failed: {result}"
        cid = result["collection_id"]
        r.ok(
            f"Ingest in {elapsed:.1f}s → {result['text_chunks']} text, "
            f"{result['image_chunks']} image chunks  (cid={cid})"
        )

        # ── List collections ──────────────────────────────────────
        cols = rag.list_collections()
        assert any(c["id"] == cid for c in cols)
        r.ok(f"Collection listed correctly")

        # ── Query (no LLM — just retrieval check) ─────────────────
        from backend.embeddings import get_text_embedder
        text_emb     = get_text_embedder()
        q_emb        = text_emb.embed_query("What is this document about?")
        store        = rag.get_store()
        raw_results  = store.query(
            query_embedding = q_emb,
            collection_ids  = [cid],
            n_results       = 3,
        )
        assert len(raw_results) > 0, "No retrieval results"
        r.ok(
            f"Retrieval: {len(raw_results)} results, "
            f"top score={1 - raw_results[0]['distance']:.3f}"
        )

        # ── Full E2E with LLM (only if Ollama is available) ────────
        health = llm_module.check_health()
        model  = os.getenv("LLM_MODEL", "qwen3:9b")
        if health["ok"] and model in health.get("models", []):
            t0 = time.time()
            answer_data = rag.query(
                question       = "Summarize the main topic of this document in one sentence.",
                collection_ids = [cid],
                n_results      = 3,
                model          = model,
                stream         = False,
            )
            elapsed = time.time() - t0
            assert isinstance(answer_data, dict)
            assert answer_data.get("answer"), "Empty LLM answer"
            assert isinstance(answer_data.get("sources"), list)
            r.ok(
                f"Full RAG query in {elapsed:.1f}s → "
                f"{len(answer_data['answer'])} chars, "
                f"{len(answer_data['sources'])} sources"
            )
            r.ok(f"Answer preview: {answer_data['answer'][:120]!r}")
        else:
            r.skip(f"Ollama / model '{model}' unavailable — LLM step skipped")

        # ── Cleanup ───────────────────────────────────────────────
        rag.delete_collection(cid)
        r.ok("Collection deleted after test")

    except Exception as exc:
        r.fail(f"Exception: {exc}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        # Restore original env
        if old_chroma is None:
            os.environ.pop("CHROMA_DB_PATH", None)
        else:
            os.environ["CHROMA_DB_PATH"] = old_chroma
        # Reset singleton
        import backend.rag_engine as rag
        rag._store = None

    return r


# ─────────────────────────────────────────────────────────────────────────────
# pytest-compatible test cases (also runnable standalone)
# ─────────────────────────────────────────────────────────────────────────────

class TestDocumentProcessor(unittest.TestCase):
    def test_pdf(self):
        r = test_document_processor()
        self.assertEqual(r.failed, 0, "\n".join(r.details))

class TestTextEmbedder(unittest.TestCase):
    def test_embed(self):
        r = test_text_embedder()
        self.assertEqual(r.failed, 0, "\n".join(r.details))

class TestVisionEmbedder(unittest.TestCase):
    def test_embed(self):
        r = test_vision_embedder()
        self.assertEqual(r.failed, 0, "\n".join(r.details))

class TestVectorStore(unittest.TestCase):
    def test_crud(self):
        r = test_vector_store()
        self.assertEqual(r.failed, 0, "\n".join(r.details))

class TestLLMClient(unittest.TestCase):
    def test_complete(self):
        r = test_llm_client()
        self.assertEqual(r.failed, 0, "\n".join(r.details))

class TestEndToEnd(unittest.TestCase):
    def test_rag(self):
        r = test_end_to_end()
        self.assertEqual(r.failed, 0, "\n".join(r.details))


# ─────────────────────────────────────────────────────────────────────────────
# Standalone runner
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    TESTS = [
        test_document_processor,
        test_text_embedder,
        test_vision_embedder,
        test_vector_store,
        test_llm_client,
        test_end_to_end,
    ]

    print("\n" + "═" * 60)
    print("  RAG System — Test Suite")
    print("═" * 60)

    total_passed = total_failed = total_skipped = 0
    for fn in TESTS:
        try:
            result = fn()
        except Exception as exc:
            result = _Result(fn.__name__)
            result.fail(f"Unhandled exception: {exc}")
        for line in result.details:
            print(line)
        print(result.summary())
        print()
        total_passed  += result.passed
        total_failed  += result.failed
        total_skipped += result.skipped

    print("═" * 60)
    print(
        f"  TOTAL   ✅ {total_passed}   ❌ {total_failed}   ⏭ {total_skipped}"
    )
    print("═" * 60 + "\n")
    sys.exit(0 if total_failed == 0 else 1)
