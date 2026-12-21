"""Pre-build the search index so the deployed app starts in seconds.

    python scripts/build_index.py

Writes data/index/{chunks.jsonl, embeddings.npy, index_meta.json}. Commit these
files to GitHub; the Streamlit app loads them instead of re-embedding the corpus.
Re-run whenever you add or remove documents in data/corpus/.
"""
from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import INDEX_DIR, get_settings  # noqa: E402
from src.pipeline import build_knowledge_base  # noqa: E402

if __name__ == "__main__":
    if "--force" in sys.argv and INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    t = time.perf_counter()
    kb = build_knowledge_base(get_settings(), use_reranker=False)
    print(f"Embedding backend: {kb.embedder.name}")
    print(f"{len(kb.documents())} documents, {len(kb.chunks)} chunks in {time.perf_counter() - t:.1f}s")
