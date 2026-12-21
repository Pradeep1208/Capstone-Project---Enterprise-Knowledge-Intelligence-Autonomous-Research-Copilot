"""Central configuration for the Enterprise Knowledge Copilot.

Every value can be overridden with an environment variable or, when running
inside Streamlit, with an entry in `.streamlit/secrets.toml` (locally) or the
"Secrets" box in Streamlit Community Cloud. Secrets are never hard-coded.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CORPUS_DIR = DATA_DIR / "corpus"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
INDEX_DIR = DATA_DIR / "index"
RESULTS_DIR = DATA_DIR / "results"

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".markdown", ".html", ".htm", ".csv", ".json")
MAX_UPLOAD_MB = 25


def _secret(name: str, default: str = "") -> str:
    """Read a setting from env vars first, then Streamlit secrets (if available)."""
    value = os.environ.get(name)
    if value:
        return value
    try:  # Streamlit is optional for CLI scripts
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


@dataclass
class Settings:
    # --- Embeddings / reranker (ONNX models via fastembed, no PyTorch needed) ---
    embedding_model: str = field(default_factory=lambda: _secret("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    reranker_model: str = field(default_factory=lambda: _secret("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2"))

    # --- LLM (any OpenAI-compatible endpoint: Groq, OpenAI, Together, Ollama, HF router...) ---
    llm_api_key: str = field(default_factory=lambda: _secret("LLM_API_KEY"))
    llm_base_url: str = field(default_factory=lambda: _secret("LLM_BASE_URL", "https://api.groq.com/openai/v1"))
    llm_model: str = field(default_factory=lambda: _secret("LLM_MODEL", "openai/gpt-oss-120b"))
    llm_temperature: float = 0.1
    llm_max_tokens: int = 1200

    # --- Chunking ---
    chunk_size: int = 1200       # characters
    chunk_overlap: int = 200
    chunk_strategy: str = "recursive"   # "recursive" | "fixed"

    # --- Retrieval ---
    candidates_per_retriever: int = 50  # top-N from BM25 and from vector search
    rrf_k: int = 60                     # Reciprocal Rank Fusion constant
    rerank_top_n: int = 30              # how many fused candidates go to the cross-encoder
    final_top_k: int = 5                # passages sent to the LLM

    # --- Corrective RAG ---
    # 0..1, below => "weak evidence". Applies to the IDF-weighted term coverage used when the
    # cross-encoder is off; with the reranker the calibrated threshold is `rerank_threshold`.
    relevance_threshold: float = field(default_factory=lambda: float(_secret("RELEVANCE_THRESHOLD", "0.30")))
    rerank_threshold: float = field(default_factory=lambda: float(_secret("RERANK_THRESHOLD", "0.10")))
    max_retries: int = 1

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    return Settings()
