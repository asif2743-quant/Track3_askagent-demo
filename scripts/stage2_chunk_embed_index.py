"""
Stage 2 — Chunking, embedding, and FAISS index.

Reads data/processed/corpus.jsonl, splits each document into word-based
chunks with overlap (CHUNK_SIZE_WORDS=200, CHUNK_OVERLAP_WORDS=40), embeds
with all-MiniLM-L6-v2, and stores the vectors in a FAISS IndexFlatIP.

Outputs:
  data/processed/chunks.jsonl
  vectorstore/faiss_index/index.faiss
  vectorstore/faiss_index/metadata.json
  notebooks/Stage2_Chunking_Embedding_Index.ipynb

Run from project root:
  python scripts/stage2_chunk_embed_index.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# --- project root on sys.path, BEFORE any project imports ------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ---------------------------------------------------------------------------

import json
from collections import Counter
from datetime import datetime, timezone

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    PROCESSED_DIR,
    VECTOR_DIR,
)

CORPUS_PATH = PROCESSED_DIR / "corpus.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
INDEX_PATH = VECTOR_DIR / "index.faiss"
METADATA_PATH = VECTOR_DIR / "metadata.json"
NOTEBOOK_PATH = ROOT / "notebooks" / "Stage2_Chunking_Embedding_Index.ipynb"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into word-based chunks with the given overlap.

    A document of N words with chunk_size S and overlap O (S > O) produces
    ceil((N - O) / (S - O)) chunks once N > S, or one chunk when N <= S.
    """
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})"
        )
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += step
    return chunks


def load_corpus() -> list[dict]:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Corpus not found at {CORPUS_PATH}. Run Stage 1 first."
        )
    return [
        json.loads(line)
        for line in CORPUS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_chunks(corpus: list[dict]) -> list[dict]:
    """Turn each document into word-based chunks, preserving all metadata."""
    all_chunks: list[dict] = []
    for doc in corpus:
        pieces = chunk_words(doc["text"], CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS)
        num_chunks = len(pieces)
        doc_word_count = len(doc["text"].split())
        for i, piece in enumerate(pieces):
            all_chunks.append(
                {
                    "chunk_id": f"{doc['doc_id']}_c{i}",
                    "doc_id": doc["doc_id"],
                    "category": doc["category"],
                    "title": doc["title"],
                    "source_url": doc["source_url"],
                    "published_date": doc["published_date"],
                    "chunk_index": i,
                    "num_chunks": num_chunks,
                    "doc_word_count": doc_word_count,
                    "chunk_word_count": len(piece.split()),
                    "text": piece,
                }
            )
    return all_chunks


def write_chunks(chunks: list[dict]) -> None:
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Embedding and index
# ---------------------------------------------------------------------------
def build_faiss_index(chunks: list[dict]) -> tuple[faiss.Index, dict]:
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    ).astype(np.float32)

    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(embeddings)
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(INDEX_PATH))

    chunks_per_doc = Counter(c["num_chunks"] for c in chunks)
    metadata = {
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dim": EMBEDDING_DIM,
        "index_type": "IndexFlatIP",
        "normalized": True,
        "num_chunks": len(chunks),
        "num_documents": len({c["doc_id"] for c in chunks}),
        "chunk_size_words": CHUNK_SIZE_WORDS,
        "chunk_overlap_words": CHUNK_OVERLAP_WORDS,
        "chunks_per_doc_min": min(chunks_per_doc) if chunks_per_doc else 0,
        "chunks_per_doc_max": max(chunks_per_doc) if chunks_per_doc else 0,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_path": str(CORPUS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "chunks_path": str(CHUNKS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "index_path": str(INDEX_PATH.relative_to(ROOT)).replace("\\", "/"),
        "chunk_size_justification": (
            f"CHUNK_SIZE_WORDS={CHUNK_SIZE_WORDS}, which is roughly "
            f"{int(CHUNK_SIZE_WORDS * 1.3)} tokens for English text "
            "(about 1.3 tokens per word). The brief suggests "
            "'about 300 tokens (e.g.)'; 200 words sits inside that band "
            "and produces 3 chunks per document on the 438-472 word corpus."
        ),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return index, metadata


def sanity_check(index: faiss.Index, chunks: list[dict]) -> None:
    """In-script retrieval check — confirm expected docs surface in the top-3
    for a handful of representative queries."""
    embedder = SentenceTransformer(EMBEDDING_MODEL)

    probes = [
        ("fee for a 36-page 5-year e-passport normal service", "PASS-001"),
        ("how to track a passport application on 9988", "PASS-005"),
        ("deadline for tax year 2026 income tax return", "TAX-001"),
        ("documents required for a Punjab learner permit", "DL-002"),
    ]

    print("\nSanity check")
    print("-" * 60)
    all_ok = True
    for query, expected in probes:
        q_vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, indices = index.search(q_vec, 3)
        top_doc_ids = [chunks[int(i)]["doc_id"] for i in indices[0] if i >= 0]
        hit = expected in top_doc_ids
        tag = "[OK]  " if hit else "[FAIL]"
        rank = top_doc_ids.index(expected) + 1 if hit else None
        print(f"  {tag} rank={rank} expected={expected} — {query[:50]}")
        if not hit:
            print(f"        top-3 doc_ids: {top_doc_ids}")
            all_ok = False
    print("-" * 60)
    print(f"All sanity checks passed: {all_ok}")


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_pipeline() -> dict:
    print("Stage 2 — chunk, embed, index")
    print("=" * 60)
    print(f"chunk_size_words = {CHUNK_SIZE_WORDS}")
    print(f"chunk_overlap_words = {CHUNK_OVERLAP_WORDS}")

    corpus = load_corpus()
    print(f"Loaded corpus: {len(corpus)} documents")

    chunks = build_chunks(corpus)
    write_chunks(chunks)
    print(f"Chunks: {len(chunks)}  (written to {CHUNKS_PATH.name})")

    index, metadata = build_faiss_index(chunks)
    print(f"FAISS index: {index.ntotal} vectors of dim {index.d}")

    sanity_check(index, chunks)

    print("\nSummary")
    print("-" * 60)
    for key in (
        "embedding_model",
        "embedding_dim",
        "num_documents",
        "num_chunks",
        "chunk_size_words",
        "chunk_overlap_words",
        "chunks_per_doc_min",
        "chunks_per_doc_max",
        "built_at",
    ):
        print(f"  {key}: {metadata[key]}")
    print("=" * 60)
    return metadata


# ---------------------------------------------------------------------------
# Notebook generator
# ---------------------------------------------------------------------------
def _md_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }


def _code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code",
        "id": cell_id,
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def write_notebook() -> Path:
    """Generate notebooks/Stage2_Chunking_Embedding_Index.ipynb."""

    intro_md = """\
# Stage 2 - Chunking, Embedding, and FAISS Index

Reads the 36-document corpus from Stage 1 and produces the retrieval index
that Stages 4-6 will use:

1. Splits every document into **word-based chunks with overlap**
   (`CHUNK_SIZE_WORDS=200`, `CHUNK_OVERLAP_WORDS=40`). A 438-472 word
   document produces **3 chunks**, giving **108 chunks total**.
2. Embeds chunks with `sentence-transformers/all-MiniLM-L6-v2`
   (384-dim, L2-normalized for cosine similarity).
3. Stores the vectors in a FAISS `IndexFlatIP` on disk.

Outputs:

- `data/processed/chunks.jsonl`
- `vectorstore/faiss_index/index.faiss`
- `vectorstore/faiss_index/metadata.json`
"""

    project_root = """\
from pathlib import Path
import os, sys

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
print('Project root:', PROJECT_ROOT)
"""

    run_pipe_md = "## 1. Run the pipeline (chunk -> embed -> index)"
    run_pipe = """\
from scripts.stage2_chunk_embed_index import run_pipeline

metadata = run_pipeline()
metadata
"""

    inspect_md = "## 2. Inspect chunks"
    inspect = """\
import json

chunks = [
    json.loads(line)
    for line in open('data/processed/chunks.jsonl', encoding='utf-8')
    if line.strip()
]
print('Total chunks:', len(chunks))

from collections import Counter
by_doc = Counter(c['doc_id'] for c in chunks)
per_doc_distribution = Counter(by_doc.values())
print('Chunks per doc (distribution):', dict(per_doc_distribution))
print('Sample chunk IDs:', [c['chunk_id'] for c in chunks[:6]])
print('Chunk keys:', sorted(chunks[0].keys()))
print()
print('First chunk (PASS-001_c0):')
print(chunks[0]['text'])
"""

    retrieve_md = "## 3. Retrieve with representative queries"
    retrieve = """\
from src.retrieval import retrieve, index_summary

print('Index summary:')
for k, v in index_summary().items():
    print(f'  {k}: {v}')

queries = [
    'What is the fee for a 36-page, 5-year e-passport normal service?',
    'How do I track my passport application status via SMS 9988?',
    'What is the deadline for filing income tax return for Tax Year 2026?',
    'What documents are required for a learner permit in Punjab?',
    'What are the NICOP fees for Zone A and Zone B?',
]

for q in queries:
    print()
    print('=' * 70)
    print('Query:', q)
    print('-' * 70)
    for rank, r in enumerate(retrieve(q, k=5), start=1):
        print(f'  [{rank}] {r["doc_id"]} (score={r["score"]:.3f}) — {r["title"]}')
        snippet = r['text'][:140].replace('\\n', ' ')
        print(f'      {snippet}...')
"""

    expected_md = "## 4. Sanity check — expected documents surface in the top-5"
    expected = """\
expected = {
    'What is the fee for a 36-page, 5-year e-passport normal service?': 'PASS-001',
    'How do I track my passport application status via SMS 9988?': 'PASS-005',
    'What is the deadline for filing income tax return for Tax Year 2026?': 'TAX-001',
    'What documents are required for a learner permit in Punjab?': 'DL-002',
    'What are the NICOP fees for Zone A and Zone B?': 'CNIC-007',
}

all_ok = True
for query, expected_doc in expected.items():
    results = retrieve(query, k=5)
    doc_ids = [r['doc_id'] for r in results]
    hit = expected_doc in doc_ids
    rank = doc_ids.index(expected_doc) + 1 if hit else None
    tag = '[OK]  ' if hit else '[FAIL]'
    print(f'{tag} rank={rank} expected={expected_doc} — {query[:55]}...')
    if not hit:
        all_ok = False
        print(f'      top-5 doc_ids were: {doc_ids}')

print()
print('All sanity checks passed:', all_ok)
"""

    files_md = "## 5. Confirm files on disk and inspect metadata"
    files = """\
from pathlib import Path
import json

for p in [
    'data/processed/chunks.jsonl',
    'vectorstore/faiss_index/index.faiss',
    'vectorstore/faiss_index/metadata.json',
]:
    f = Path(p)
    print(f'[OK] {p} — {f.stat().st_size:,} bytes' if f.exists() else f'[MISSING] {p}')

print()
print('metadata.json contents:')
print(json.dumps(json.load(open('vectorstore/faiss_index/metadata.json')), indent=2))
"""

    checklist_md = """\
## Stage 2 checklist

- [ ] 108 chunks written to `chunks.jsonl` (3 per document)
- [ ] 108 embedding vectors of dimension 384 saved to `index.faiss`
- [ ] Sanity check: all five expected documents in the top-5
- [ ] `metadata.json` records the model, dimension, chunk parameters,
      chunk counts, and the chunk-size justification

## Handoff to Stage 3 — Tools

Stage 3 defines the two deterministic tools that Stage 5's tool agent will call:

- `fee_calculator(service, ...)` — passport, CNIC, or driving-licence fees
- `processing_date_calculator(start_date, working_days, include_weekends)`

The tools are pure Python and independent of the retrieval index, so Stage 3
can run even before the retrieval tests are finished. Stages 4 and 5 then
combine retrieval, tools, and the Groq LLM inside LangGraph.
"""

    cells = [
        _md_cell("s2-intro", intro_md),
        _code_cell("s2-root", project_root),
        _md_cell("s2-run-md", run_pipe_md),
        _code_cell("s2-run", run_pipe),
        _md_cell("s2-inspect-md", inspect_md),
        _code_cell("s2-inspect", inspect),
        _md_cell("s2-retrieve-md", retrieve_md),
        _code_cell("s2-retrieve", retrieve),
        _md_cell("s2-expected-md", expected_md),
        _code_cell("s2-expected", expected),
        _md_cell("s2-files-md", files_md),
        _code_cell("s2-files", files),
        _md_cell("s2-checklist", checklist_md),
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK_PATH.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    return NOTEBOOK_PATH


if __name__ == "__main__":
    run_pipeline()
    nb_path = write_notebook()
    print(f"\nNotebook written: {nb_path}")
    print("Stage 2 complete. Open notebooks/Stage2_Chunking_Embedding_Index.ipynb")