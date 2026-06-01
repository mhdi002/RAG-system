"""
Document processor for the RAG system.

Supported inputs:
  • PDF  — extracts text chunks *and* embedded images (PyMuPDF)
  • Image — PNG / JPG / WEBP / GIF / BMP / TIFF
  • Text  — .txt / .md / .rst / .csv / .json

Returns a list of typed dataclass chunks ready for embedding and storage.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Union

from PIL import Image

logger = logging.getLogger(__name__)

# ── Chunking parameters (env-overridable) ─────────────────────────────────────
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",    "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
MIN_IMAGE_PX  = int(os.getenv("MIN_IMAGE_PX",  "64"))   # skip tiny images


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    type:     Literal["text"] = "text"
    content:  str             = ""
    page:     int             = 0
    source:   str             = ""
    metadata: dict            = field(default_factory=dict)


@dataclass
class ImageChunk:
    type:      Literal["image"] = "image"
    image:     "Image.Image | None" = None
    image_b64: str              = ""        # PNG base64 for storage / display
    page:      int              = 0
    source:    str              = ""
    caption:   str              = ""
    metadata:  dict             = field(default_factory=dict)


Chunk = Union[TextChunk, ImageChunk]


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping fixed-size character chunks."""
    text = text.strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        piece = text[start: start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def _pil_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _make_text_chunk(content: str, page: int, source: str) -> TextChunk:
    return TextChunk(
        content=content,
        page=page,
        source=source,
        metadata={"file": source, "page": page, "type": "text"},
    )


def _make_image_chunk(img: Image.Image, page: int, source: str, caption: str, extra: dict | None = None) -> ImageChunk:
    b64 = _pil_to_b64(img)
    meta: dict = {"file": source, "page": page, "type": "image",
                  "width": img.width, "height": img.height}
    if extra:
        meta.update(extra)
    return ImageChunk(
        image=img,
        image_b64=b64,
        page=page,
        source=source,
        caption=caption,
        metadata=meta,
    )


# ─────────────────────────────────────────────────────────────────────────────
# PDF processor
# ─────────────────────────────────────────────────────────────────────────────

def process_pdf(file_path: Union[str, Path]) -> list[Chunk]:
    """
    Extract text chunks *and* images from every page of a PDF.

    Uses PyMuPDF (fitz) for both:
      - `page.get_text("text")` for textual content
      - `page.get_images(full=True)` + `doc.extract_image(xref)` for embedded images
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("PyMuPDF is required: pip install PyMuPDF") from exc

    file_path = Path(file_path)
    chunks: list[Chunk] = []
    doc = fitz.open(str(file_path))

    for page_num, page in enumerate(doc, start=1):
        # ── Text ──────────────────────────────────────────────────────────
        raw_text = page.get_text("text")
        if raw_text.strip():
            for piece in _split_text(raw_text):
                chunks.append(_make_text_chunk(piece, page_num, file_path.name))

        # ── Images ────────────────────────────────────────────────────────
        seen_xrefs: set[int] = set()
        for img_idx, img_info in enumerate(page.get_images(full=True)):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                raw = doc.extract_image(xref)
                img = Image.open(io.BytesIO(raw["image"])).convert("RGB")
                if img.width < MIN_IMAGE_PX or img.height < MIN_IMAGE_PX:
                    continue
                caption = (
                    f"Image #{img_idx + 1} from '{file_path.name}', page {page_num} "
                    f"({img.width}×{img.height} px)"
                )
                chunks.append(
                    _make_image_chunk(
                        img, page_num, file_path.name, caption,
                        extra={"img_index": img_idx},
                    )
                )
            except Exception as exc:
                logger.warning("Skip image xref=%d page=%d: %s", xref, page_num, exc)

    doc.close()
    text_n  = sum(1 for c in chunks if c.type == "text")
    image_n = sum(1 for c in chunks if c.type == "image")
    logger.info(
        "PDF '%s' → %d chunks (%d text, %d image)",
        file_path.name, len(chunks), text_n, image_n,
    )
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Image processor
# ─────────────────────────────────────────────────────────────────────────────

def process_image(file_path: Union[str, Path]) -> list[ImageChunk]:
    """Process a standalone image file."""
    file_path = Path(file_path)
    img     = Image.open(str(file_path)).convert("RGB")
    caption = f"Image: '{file_path.name}' ({img.width}×{img.height} px)"
    return [_make_image_chunk(img, 1, file_path.name, caption)]


# ─────────────────────────────────────────────────────────────────────────────
# Text/Markdown processor
# ─────────────────────────────────────────────────────────────────────────────

def process_text_file(file_path: Union[str, Path]) -> list[TextChunk]:
    """Process a plain-text / Markdown file."""
    file_path = Path(file_path)
    text = file_path.read_text(encoding="utf-8", errors="replace")
    return [
        _make_text_chunk(piece, 1, file_path.name)
        for piece in _split_text(text)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Unified entry-point
# ─────────────────────────────────────────────────────────────────────────────

PDF_EXTS   = {".pdf"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".tiff", ".tif"}
TEXT_EXTS  = {".txt", ".md", ".rst", ".csv", ".json"}


def process_file(file_path: Union[str, Path]) -> list[Chunk]:
    """Auto-detect file type and dispatch to the appropriate processor."""
    file_path = Path(file_path)
    ext = file_path.suffix.lower()

    if ext in PDF_EXTS:
        return process_pdf(file_path)
    if ext in IMAGE_EXTS:
        return process_image(file_path)
    if ext in TEXT_EXTS:
        return process_text_file(file_path)

    # Unknown extension — attempt plain-text
    try:
        return process_text_file(file_path)
    except Exception:
        raise ValueError(f"Unsupported or unreadable file type: {ext!r}")


ALLOWED_EXTENSIONS = PDF_EXTS | IMAGE_EXTS | TEXT_EXTS
