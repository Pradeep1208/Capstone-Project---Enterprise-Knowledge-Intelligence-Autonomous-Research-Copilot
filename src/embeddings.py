"""Dense embeddings.

Primary backend: `fastembed` (ONNX Runtime) with BAAI/bge-small-en-v1.5 –
a 384-dimensional sentence-embedding model that runs on CPU without PyTorch,
which keeps the Streamlit Community Cloud build small.

Fallback backend: LSA (TF-IDF + truncated SVD). It is used automatically when
the neural model cannot be downloaded (e.g. offline machine), so the app never
fails to start. The UI shows which backend is active.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def _normalise(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class Embedder:
    def __init__(self, model_name: str, allow_fallback: bool = True, backend: str = "auto"):
        self.model_name = model_name
        self.backend = "fastembed"
        self._model = None
        self._lsa = None
        if backend == "lsa":
            self.backend = "lsa"
            return
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=model_name)
            # tiny smoke test so a broken download fails here, not mid-query
            list(self._model.embed(["warm-up"]))
        except Exception as exc:
            if not allow_fallback:
                raise
            log.warning("fastembed unavailable (%s) – using LSA fallback", exc)
            self.backend = "lsa"
            self._model = None

    @property
    def name(self) -> str:
        return self.model_name if self.backend == "fastembed" else "LSA (TF-IDF + SVD) fallback"

    # LSA needs to see the corpus once
    def fit(self, texts: list[str]) -> None:
        if self.backend != "lsa":
            return
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline

        n_comp = max(2, min(256, len(texts) - 1))
        self._lsa = make_pipeline(
            TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1, ngram_range=(1, 2), max_features=60000),
            TruncatedSVD(n_components=n_comp, random_state=42),
        )
        self._lsa.fit(texts)

    def embed_documents(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if self.backend == "fastembed":
            vecs = list(self._model.embed(texts, batch_size=batch_size))
            return _normalise(np.vstack(vecs))
        if self._lsa is None:
            self.fit(texts)
        return _normalise(self._lsa.transform(texts))

    def embed_query(self, query: str) -> np.ndarray:
        if self.backend == "fastembed":
            vec = next(iter(self._model.query_embed(query)))
            return _normalise(np.asarray(vec)[None, :])[0]
        return _normalise(self._lsa.transform([query]))[0]
