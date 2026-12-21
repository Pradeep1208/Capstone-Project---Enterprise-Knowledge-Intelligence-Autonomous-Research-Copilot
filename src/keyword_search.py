"""BM25 keyword index (Robertson & Zaragoza, 2009) on a sparse matrix.

Score(q, d) = sum_t IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))

Exact-term matching matters for enterprise questions that contain identifiers,
ticker symbols, form numbers ("10-K") or line-item names.
"""
from __future__ import annotations

import re

import numpy as np
from scipy import sparse

_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was were what "
    "which who will with does did do their they them than then there these those into over under per".split()
)


_FISCAL = re.compile(r"\bfy\s?'?(\d{4}|\d{2})\b", re.IGNORECASE)


def _expand_fiscal(m: re.Match) -> str:
    year = m.group(1)
    return f"fiscal {year if len(year) == 4 else '20' + year}"


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens without stop words; 'FY22'/'FY2022' -> 'fiscal 2022'."""
    text = _FISCAL.sub(_expand_fiscal, text.lower())
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        self._docs: list[list[str]] = []
        self._matrix: sparse.csc_matrix | None = None
        self._idf: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._docs)

    def add(self, texts: list[str]) -> None:
        self._docs.extend(tokenize(t) for t in texts)
        self._build()

    def _build(self) -> None:
        rows, cols, vals = [], [], []
        for d, toks in enumerate(self._docs):
            counts: dict[int, int] = {}
            for tok in toks:
                j = self.vocab.setdefault(tok, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            rows.extend([d] * len(counts))
            cols.extend(counts.keys())
            vals.extend(counts.values())
        n_docs, n_terms = len(self._docs), len(self.vocab)
        tf = sparse.csr_matrix((np.asarray(vals, dtype=np.float32), (rows, cols)), shape=(n_docs, n_terms))
        doc_len = np.asarray([len(t) for t in self._docs], dtype=np.float32)
        avgdl = float(doc_len.mean()) if n_docs else 1.0
        df = np.bincount(cols, minlength=n_terms).astype(np.float32)
        self._idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # pre-compute the BM25 term weight for every (doc, term) pair
        tf = tf.tocoo()
        denom = tf.data + self.k1 * (1 - self.b + self.b * doc_len[tf.row] / avgdl)
        weights = tf.data * (self.k1 + 1) / denom
        self._matrix = sparse.csc_matrix((weights, (tf.row, tf.col)), shape=(n_docs, n_terms))

    def idf_lookup(self) -> dict[str, float]:
        if self._idf is None:
            return {}
        if getattr(self, "_idf_cache_n", -1) != len(self._docs):
            self._idf_cache = {t: float(self._idf[j]) for t, j in self.vocab.items()}
            self._idf_cache_n = len(self._docs)
        return self._idf_cache

    def scores(self, query: str) -> np.ndarray:
        if self._matrix is None:
            return np.zeros(0)
        ids = [self.vocab[t] for t in tokenize(query) if t in self.vocab]
        if not ids:
            return np.zeros(len(self._docs), dtype=np.float32)
        sub = self._matrix[:, ids]
        return np.asarray(sub @ self._idf[ids]).ravel()

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        s = self.scores(query)
        if s.size == 0 or not s.any():
            return []
        k = min(top_k, int((s > 0).sum()))
        idx = np.argpartition(-s, k - 1)[:k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx]
