"""
Embedding models for the RAG system.

- TextEmbedder  : nomic-embed-text-v2-moe (GGUF via llama-cpp-python)
- VisionEmbedder: nomic-ai/nomic-embed-vision-v1.5 (HuggingFace Transformers)

Both produce 768-dim L2-normalised embeddings in the *same* latent space,
enabling cross-modal retrieval (text query → image results and vice versa).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ── Runtime-configurable paths  (set via .env or start.sh / start.ps1) ────────
# TEXT_EMBED_MODEL_PATH must be supplied by the user – no default baked in.
TEXT_MODEL_PATH   = os.getenv("TEXT_EMBED_MODEL_PATH", "")
VISION_MODEL_NAME = os.getenv("VISION_EMBED_MODEL",    "nomic-ai/nomic-embed-vision-v1.5")
HF_CACHE_DIR      = os.getenv("HF_CACHE_DIR",          None)  # None = default HF cache

# ── Singletons ────────────────────────────────────────────────────────────────
_text_embedder:   "TextEmbedder | None"   = None
_vision_embedder: "VisionEmbedder | None" = None


# ─────────────────────────────────────────────────────────────────────────────
# Text Embedder
# ─────────────────────────────────────────────────────────────────────────────

class TextEmbedder:
    """
    Wraps nomic-embed-text-v2-moe.Q8_0.gguf via llama-cpp-python.

    Task prefixes (nomic convention):
        search_document – for passages to be indexed
        search_query    – for questions / user queries
    """

    def __init__(self, model_path: str = ""):
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "llama-cpp-python is not installed. "
                "Run: pip install llama-cpp-python"
            ) from exc

        resolved = model_path or TEXT_MODEL_PATH
        if not resolved:
            raise EnvironmentError(
                "TEXT_EMBED_MODEL_PATH is not set.\n"
                "Edit start.sh / start.ps1 and set TEXT_EMBED_MODEL_PATH "
                "to the full path of your nomic-embed-text GGUF file."
            )
        model_path = resolved
        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Text embedding model not found: {model_path}\n"
                "Check TEXT_EMBED_MODEL_PATH in start.sh / start.ps1."
            )

        logger.info("Loading text embedder from %s …", model_path)
        self._llm = Llama(
            model_path=model_path,
            embedding=True,
            pooling_type=1,          # 1 = mean pooling (required for nomic)
            n_ctx=2048,
            n_threads=min(8, (os.cpu_count() or 4)),
            n_gpu_layers=-1,         # offload all layers to GPU if available
            verbose=False,
        )
        logger.info("Text embedder ready.")

    # ── Public API ────────────────────────────────────────────────────────

    def embed_document(self, text: str) -> list[float]:
        """Embed a passage for indexing."""
        return self._embed(f"search_document: {text}")

    def embed_query(self, text: str) -> list[float]:
        """Embed a user query."""
        return self._embed(f"search_query: {text}")

    # ── Internal ──────────────────────────────────────────────────────────

    def _embed(self, text: str) -> list[float]:
        raw = self._llm.create_embedding(text)
        vec = raw["data"][0]["embedding"]
        return _l2_norm(vec)


# ─────────────────────────────────────────────────────────────────────────────
# Vision Embedder
# ─────────────────────────────────────────────────────────────────────────────

class VisionEmbedder:
    """
    Wraps nomic-ai/nomic-embed-vision-v1.5 via HuggingFace Transformers.

    Produces 768-dim embeddings aligned with nomic-embed-text, enabling
    cross-modal search from a text query.
    """

    def __init__(self, model_name: str = VISION_MODEL_NAME):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise ImportError(
                "transformers and torch are required for the vision embedder."
            ) from exc

        import torch  # re-import for type reference below

        logger.info("Loading vision embedder: %s …", model_name)

        self._processor = AutoImageProcessor.from_pretrained(
            model_name,
            cache_dir=HF_CACHE_DIR,
        )
        self._model = AutoModel.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir=HF_CACHE_DIR,
        )
        self._model.eval()

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = self._model.to(self._device)
        logger.info("Vision embedder ready on %s.", self._device)

    # ── Public API ────────────────────────────────────────────────────────

    def embed(self, image: "Union[Image.Image, str, Path]") -> list[float]:
        """Embed an image (PIL Image, file path, or Path object)."""
        import torch
        import torch.nn.functional as F

        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")

        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        # Mean-pool patch tokens, then L2-normalise
        emb = outputs.last_hidden_state.mean(dim=1)
        emb = F.normalize(emb, p=2, dim=1)
        return emb[0].cpu().tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers & singletons
# ─────────────────────────────────────────────────────────────────────────────

def _l2_norm(vec: list[float]) -> list[float]:
    arr  = np.array(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 1e-9:
        arr /= norm
    return arr.tolist()


def get_text_embedder() -> TextEmbedder:
    global _text_embedder
    if _text_embedder is None:
        _text_embedder = TextEmbedder()
    return _text_embedder


def get_vision_embedder() -> VisionEmbedder:
    global _vision_embedder
    if _vision_embedder is None:
        _vision_embedder = VisionEmbedder()
    return _vision_embedder
