"""In-memory vector index (cosine similarity on L2-normalised vectors).

For a demo corpus of a few thousand chunks a NumPy matrix is faster and far
simpler to deploy than a database. The interface (`add`, `search`) mirrors a
vector DB, so it can be swapped for ChromaDB, Qdrant or pgvector later.
"""
from __future__ import annotations

import numpy as np


class VectorIndex:
    def __init__(self, dim: int | None = None):
        self.matrix = np.zeros((0, dim or 1), dtype=np.float32)

    def __len__(self) -> int:
        return self.matrix.shape[0]

    def add(self, vectors: np.ndarray) -> None:
        if vectors.size == 0:
            return
        self.matrix = vectors.astype(np.float32) if len(self) == 0 else np.vstack([self.matrix, vectors])

    def search(self, query_vec: np.ndarray, top_k: int = 50) -> list[tuple[int, float]]:
        if len(self) == 0:
            return []
        scores = self.matrix @ query_vec.astype(np.float32)
        k = min(top_k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]
