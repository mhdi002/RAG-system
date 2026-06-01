"""
LLM interface: routes requests to Qwen3 (qwen3:9b) via Ollama.

Supports:
  - Streaming and non-streaming completions
  - Injecting retrieved context chunks into the system prompt
  - Simple health check to verify Ollama is reachable
"""

from __future__ import annotations

import logging
import os
from typing import Generator, Iterator

import requests

logger = logging.getLogger(__name__)

OLLAMA_HOST  = os.getenv("OLLAMA_HOST",  "http://localhost:11434")
DEFAULT_MODEL = os.getenv("LLM_MODEL",   "qwen3.5:9b")
REQUEST_TIMEOUT = 120  # seconds for streaming chunks


# ─────────────────────────────────────────────────────────────────────────────
# Prompt construction
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert knowledge assistant powered by a Retrieval-Augmented Generation (RAG) system.
You have access to relevant document excerpts retrieved from the user's knowledge base.

Instructions:
1. Answer the user's question using ONLY the information from the provided context.
2. If the context contains images, describe relevant visual content that helps answer the question.
3. If the context does not contain enough information to answer, say so clearly.
4. Cite the source file and page number when referencing a specific excerpt.
5. Be concise but thorough. Format with markdown when it aids clarity.
"""


def _build_messages(query: str, context_chunks: list[dict]) -> list[dict]:
    """Build the Ollama message list from retrieved chunks + user query."""
    context_parts: list[str] = []

    for idx, chunk in enumerate(context_chunks, start=1):
        meta       = chunk.get("metadata", {})
        src        = meta.get("file",       meta.get("source", "unknown"))
        page       = meta.get("page",       "?")
        chunk_type = meta.get("chunk_type", "text")
        dist       = chunk.get("distance",  None)
        dist_str   = f" (score: {1 - dist:.3f})" if dist is not None else ""

        if chunk_type == "image":
            caption = meta.get("caption", chunk.get("document", ""))
            context_parts.append(
                f"[{idx}] IMAGE from '{src}' page {page}{dist_str}\n"
                f"Caption: {caption}"
            )
        else:
            text = chunk.get("document", "")
            context_parts.append(
                f"[{idx}] TEXT from '{src}' page {page}{dist_str}\n"
                f"{text}"
            )

    context_block = "\n\n---\n\n".join(context_parts) if context_parts else "No context retrieved."

    user_content = (
        f"## Retrieved Context\n\n{context_block}\n\n"
        f"---\n\n## Question\n\n{query}"
    )

    return [
        {"role": "system",  "content": SYSTEM_PROMPT},
        {"role": "user",    "content": user_content},
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Ollama client
# ─────────────────────────────────────────────────────────────────────────────

def check_health() -> dict:
    """Return {'ok': True/False, 'models': [...]}."""
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": str(exc), "models": []}


def complete(
    query:          str,
    context_chunks: list[dict],
    model:          str = DEFAULT_MODEL,
    temperature:    float = 0.2,
    stream:         bool  = False,
) -> "str | Iterator[str]":
    """
    Non-streaming: returns full response string.
    Streaming:     returns a generator that yields text tokens.
    """
    messages = _build_messages(query, context_chunks)
    payload  = {
        "model":    model,
        "messages": messages,
        "stream":   stream,
        "think":    False,
        "options": {
            "temperature": temperature,
            "num_ctx":     4096,
        },
    }

    if not stream:
        return _complete_sync(payload, model)
    return _complete_stream(payload, model)


def _complete_sync(payload: dict, model: str) -> str:
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]
    except requests.Timeout:
        raise TimeoutError(f"Ollama ({model}) timed out after {REQUEST_TIMEOUT}s.")
    except requests.HTTPError as exc:
        raise RuntimeError(f"Ollama HTTP error: {exc.response.status_code} – {exc.response.text}") from exc
    except Exception as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc


def _strip_think(buf: str, in_think: bool) -> tuple[str, bool]:
    """Remove <think>...</think> blocks from a text buffer incrementally."""
    out = []
    while True:
        if in_think:
            end = buf.find("</think>")
            if end != -1:
                buf = buf[end + 8:]
                in_think = False
            else:
                buf = ""
                break
        else:
            start = buf.find("<think>")
            if start != -1:
                out.append(buf[:start])
                buf = buf[start + 7:]
                in_think = True
            else:
                out.append(buf)
                buf = ""
                break
    return "".join(out), in_think


def _complete_stream(payload: dict, model: str) -> Generator[str, None, None]:
    import json as _json
    in_think = False
    try:
        with requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json=payload,
            stream=True,
            timeout=REQUEST_TIMEOUT,
        ) as resp:
            resp.raise_for_status()
            buf = ""
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    obj = _json.loads(line)
                except ValueError:
                    continue
                token = obj.get("message", {}).get("content", "")
                if token:
                    buf += token
                    visible, in_think = _strip_think(buf, in_think)
                    buf = ""
                    if visible:
                        yield visible
                if obj.get("done", False):
                    break
    except Exception as exc:
        raise RuntimeError(f"Ollama streaming failed: {exc}") from exc
