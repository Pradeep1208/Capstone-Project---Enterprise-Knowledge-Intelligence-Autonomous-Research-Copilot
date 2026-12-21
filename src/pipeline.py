"""Factory that wires all components together (used by the app and the scripts)."""
from __future__ import annotations

from typing import Callable

from .config import CORPUS_DIR, INDEX_DIR, Settings
from .embeddings import Embedder
from .hybrid_retrieval import KnowledgeBase
from .ingestion import corpus_signature, load_directory
from .llm import LLMClient
from .rag_orchestrator import RAGOrchestrator
from .reranker import Reranker


def build_knowledge_base(settings: Settings, use_reranker: bool = True, persist: bool = True,
                         status: Callable[[str], None] = print) -> KnowledgeBase:
    status("Loading embedding model…")
    embedder = Embedder(settings.embedding_model)
    reranker = None
    if use_reranker:
        status("Loading cross-encoder reranker…")
        reranker = Reranker(settings.reranker_model)
    kb = KnowledgeBase(settings, embedder, reranker)

    signature = corpus_signature(CORPUS_DIR)
    status("Loading index…")
    if kb.try_load(signature, INDEX_DIR):
        if kb.reembedded and kb.embedder.backend == "fastembed" and persist:
            try:  # cache the new neural embeddings so the next start is instant
                kb.save(signature, INDEX_DIR)
            except OSError:
                pass
        status(f"Loaded pre-built index: {len(kb.chunks)} chunks")
        return kb

    status("Parsing documents in data/corpus (first run only)…")
    pages = load_directory(CORPUS_DIR)
    status(f"Embedding {len(pages)} pages – this can take a few minutes on the first run…")
    kb.add_pages(pages)
    if persist:
        try:
            kb.save(signature, INDEX_DIR)
        except OSError:
            pass  # read-only file system: keep the in-memory index
    status(f"Index ready: {len(kb.chunks)} chunks")
    return kb


def build_orchestrator(kb: KnowledgeBase, settings: Settings) -> RAGOrchestrator:
    return RAGOrchestrator(kb, LLMClient(settings), settings)
