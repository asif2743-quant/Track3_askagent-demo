"""
FAISS retrieval module for AskAgent.
...
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    PROCESSED_DIR,
    TOP_K,
    VECTOR_DIR,
)

CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
INDEX_PATH = VECTOR_DIR / "index.faiss"
METADATA_PATH = VECTOR_DIR / "metadata.json"

_embedder: SentenceTransformer | None = None
_index = None
_chunks: list[dict] | None = None


def _load_all():
    """Lazy-load embedder, FAISS index, and chunks. Raises clear errors if
    Stage 2 has not been run yet, or if the index and chunks are out of sync."""
    global _embedder, _index, _chunks

    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)

    if _index is None:
        if not INDEX_PATH.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {INDEX_PATH}. Run Stage 2 first."
            )
        _index = faiss.read_index(str(INDEX_PATH))

    if _chunks is None:
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {CHUNKS_PATH}. Run Stage 2 first."
            )
        _chunks = [
            json.loads(line)
            for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if _index.ntotal != len(_chunks):
        raise ValueError(
            f"Index and chunks are out of sync: index has {_index.ntotal} "
            f"vectors but chunks.jsonl has {len(_chunks)} records. "
            "Re-run Stage 2."
        )

    return _embedder, _index, _chunks


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    """Return the top-k chunks for a query, ranked by cosine similarity.

    Each result contains: chunk_id, doc_id, category, title, source_url,
    published_date, chunk_index, num_chunks, doc_word_count,
    chunk_word_count, text, score.
    """
    if not query or not query.strip():
        return []

    embedder, index, chunks = _load_all()
    if index.ntotal == 0:
        raise ValueError("FAISS index is empty. Re-run Stage 2.")

    q_vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
    k = max(1, min(k, index.ntotal))
    scores, indices = index.search(q_vec, k)

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = dict(chunks[int(idx)])
        chunk["score"] = float(score)
        results.append(chunk)
    return results


def retrieve_documents(
    query: str, k: int = TOP_K, max_per_doc: int = 2
) -> list[dict]:
    """Like retrieve(), but caps how many chunks can come from the same
    document, so citations span multiple sources."""
    raw = retrieve(query, k=k * max_per_doc)
    seen: dict[str, int] = {}
    out: list[dict] = []
    for chunk in raw:
        doc_id = chunk["doc_id"]
        if seen.get(doc_id, 0) >= max_per_doc:
            continue
        seen[doc_id] = seen.get(doc_id, 0) + 1
        out.append(chunk)
        if len(out) >= k:
            break
    return out


def index_summary() -> dict:
    """Return metadata about the loaded index (used by notebooks)."""
    _, index, chunks = _load_all()
    return {
        "num_chunks": index.ntotal,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "index_path": str(INDEX_PATH),
        "chunks_path": str(CHUNKS_PATH),
        "sample_chunk_keys": sorted(chunks[0].keys()) if chunks else [],
    }