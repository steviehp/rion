"""
retrieval_gate.py — Query the FAISS vault index and inject context into prompts.

The index is loaded once and cached in module state on first call.

Usage:
    from src.retrieval_gate import retrieve, build_prompt

    hits = retrieve("what is memory gated training", k=3)
    prompt = build_prompt("what is memory gated training", k=3)
"""

from __future__ import annotations
from pathlib import Path
from typing import Optional

# ── Module-level cache ────────────────────────────────────────────────────────

_index  = None
_chunks = None
_embed_model = None


def _load(index_path: Optional[Path] = None, meta_path: Optional[Path] = None):
    global _index, _chunks, _embed_model

    from src.faiss_indexer import load_index, INDEX_PATH, META_PATH, MODEL_NAME
    from sentence_transformers import SentenceTransformer

    _index, _chunks = load_index(
        index_path or INDEX_PATH,
        meta_path  or META_PATH,
    )
    _embed_model = SentenceTransformer(MODEL_NAME)
    print(f"[retrieval_gate] Loaded index ({len(_chunks)} chunks)")


def _ensure_loaded():
    if _index is None:
        _load()


# ── Public API ────────────────────────────────────────────────────────────────

def retrieve(query: str, k: int = 3, min_score: float = 0.40) -> list[dict]:
    """Return top-k vault chunks most relevant to query.

    Each result: {"text": str, "source": str, "score": float}
    Score is cosine similarity (0–1). Only chunks above min_score are returned.
    Lower min_score → more results but noisier context.
    """
    _ensure_loaded()

    vec = _embed_model.encode([query], normalize_embeddings=True).astype("float32")
    scores, indices = _index.search(vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or float(score) < min_score:
            continue
        chunk = _chunks[idx]
        results.append({
            "text":   chunk["text"],
            "source": chunk["source"],
            "score":  float(score),
        })
    return results


def build_prompt(user_query: str, k: int = 3, max_context_chars: int = 1000,
                 min_score: float = 0.40) -> str:
    """Build a retrieval-augmented prompt for the Rion language model.

    Only injects context when retrieved chunks are actually relevant (score >= min_score).
    If nothing relevant is found, returns the raw query unchanged.

    Format when context exists:
        [Memory: <source>]
        <chunk text>

        [Memory: <source>]
        ...

        <user_query>
    """
    hits = retrieve(user_query, k=k, min_score=min_score)

    if not hits:
        # No relevant vault memory — pass the query through unmodified
        return user_query

    context_parts = []
    total = 0
    for hit in hits:
        block = f"[Memory: {hit['source']}  score={hit['score']:.2f}]\n{hit['text'].strip()}"
        if total + len(block) > max_context_chars:
            break
        context_parts.append(block)
        total += len(block)

    if not context_parts:
        return user_query

    context = "\n\n".join(context_parts)
    return f"{context}\n\n{user_query}"


def reload():
    """Force reload the index from disk (call after rebuilding)."""
    global _index, _chunks, _embed_model
    _index = _chunks = _embed_model = None
    _ensure_loaded()
