"""Knowledge base + retrieval pipelines.

Four retrieval configurations are exposed so they can be compared in the
evaluation:

    vector         dense embeddings only (baseline)
    bm25           keyword only
    hybrid         BM25 + vector, fused with Reciprocal Rank Fusion
    hybrid_rerank  hybrid, then cross-encoder reranking of the top candidates

RRF (Cormack et al., 2009): score(d) = sum_r 1 / (k + rank_r(d))
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_pages
from .config import INDEX_DIR, Settings
from .embeddings import Embedder
from .ingestion import Page
from .keyword_search import BM25Index
from .reranker import Reranker, sigmoid
from .vector_search import VectorIndex

MODES = {
    "vector": "Vector only (baseline)",
    "bm25": "BM25 keyword only",
    "hybrid": "Hybrid (BM25 + vector, RRF)",
    "hybrid_rerank": "Hybrid + cross-encoder reranker",
}


@dataclass
class Retrieved:
    chunk: Chunk
    score: float                       # final score used for ordering
    relevance: float = 0.0             # 0..1 estimate used by corrective RAG
    signals: dict = field(default_factory=dict)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


class KnowledgeBase:
    def __init__(self, settings: Settings, embedder: Embedder, reranker: Reranker | None,
                 fit_embedder: bool = True):
        self.s = settings
        self.embedder = embedder
        self.reranker = reranker
        self.fit_embedder = fit_embedder   # False for session KBs that share a fitted LSA model
        self.chunks: list[Chunk] = []
        self.vectors = VectorIndex()
        self.bm25 = BM25Index()
        self.build_seconds = 0.0
        self.reembedded = False

    # ------------------------------------------------------------------ build
    def add_pages(self, pages: list[Page]) -> int:
        new_chunks = chunk_pages(pages, self.s.chunk_size, self.s.chunk_overlap, self.s.chunk_strategy)
        existing = {c.chunk_id for c in self.chunks}
        new_chunks = [c for c in new_chunks if c.chunk_id not in existing]
        if not new_chunks:
            return 0
        t0 = time.perf_counter()
        texts = [self._embed_text(c) for c in new_chunks]
        if self.embedder.backend == "lsa" and not self.chunks and self.fit_embedder:
            self.embedder.fit(texts)
        self.vectors.add(self.embedder.embed_documents(texts))
        self.bm25.add([self._embed_text(c) for c in new_chunks])
        self.chunks.extend(new_chunks)
        self.build_seconds += time.perf_counter() - t0
        return len(new_chunks)

    @staticmethod
    def _embed_text(c: Chunk) -> str:
        # prepend the title so "AMD" / "Boeing" questions match the right filing
        return f"{c.title}. {c.section}\n{c.text}" if c.section else f"{c.title}.\n{c.text}"

    def remove_document(self, doc_id: str) -> None:
        keep = [i for i, c in enumerate(self.chunks) if c.doc_id != doc_id]
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors.matrix = self.vectors.matrix[keep] if keep else self.vectors.matrix[:0]
        self.bm25 = BM25Index()
        self.bm25.add([self._embed_text(c) for c in self.chunks])

    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c.doc_id, {"doc_id": c.doc_id, "title": c.title, "source": c.source,
                                           "type": c.metadata.get("file_type", ""), "chunks": 0, "pages": set()})
            d["chunks"] += 1
            if c.page is not None:
                d["pages"].add(c.page)
        for d in docs.values():
            d["pages"] = len(d["pages"]) or "—"
        return list(docs.values())

    # ------------------------------------------------------------- persistence
    def save(self, signature: str, directory: Path = INDEX_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.vectors.matrix)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        meta = {"signature": signature, "embedding_model": self.embedder.name,
                "chunk_size": self.s.chunk_size, "chunk_overlap": self.s.chunk_overlap,
                "chunk_strategy": self.s.chunk_strategy, "n_chunks": len(self.chunks)}
        (directory / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def try_load(self, signature: str, directory: Path = INDEX_DIR) -> bool:
        """Load a pre-built index if it matches the corpus + model + chunking settings."""
        meta_path = directory / "index_meta.json"
        if not meta_path.exists():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = {"signature": signature, "chunk_size": self.s.chunk_size,
                    "chunk_overlap": self.s.chunk_overlap, "chunk_strategy": self.s.chunk_strategy}
        if any(meta.get(k) != v for k, v in expected.items()):
            return False
        t0 = time.perf_counter()
        with open(directory / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [Chunk(**json.loads(line)) for line in f]
        texts = [self._embed_text(c) for c in self.chunks]
        self.vectors = VectorIndex()
        npy = directory / "embeddings.npy"
        if meta.get("embedding_model") == self.embedder.name and npy.exists() and self.embedder.backend == "fastembed":
            self.vectors.add(np.load(npy))          # pre-computed neural embeddings
        else:                                       # re-embed (e.g. LSA fallback or new model)
            self.embedder.fit(texts)
            self.vectors.add(self.embedder.embed_documents(texts))
            self.reembedded = True
        self.bm25 = BM25Index()
        self.bm25.add(texts)
        self.build_seconds = time.perf_counter() - t0
        return len(self.chunks) == len(self.vectors)

    # --------------------------------------------------------------- retrieval
    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int | None = None,
                 doc_filter: list[str] | None = None) -> list[Retrieved]:
        top_k = top_k or self.s.final_top_k
        n = self.s.candidates_per_retriever
        allowed = set(doc_filter) if doc_filter else None

        def ok(i: int) -> bool:
            return allowed is None or self.chunks[i].doc_id in allowed

        vec_hits: list[tuple[int, float]] = []
        bm_hits: list[tuple[int, float]] = []
        if mode in ("vector", "hybrid", "hybrid_rerank"):
            q = self.embedder.embed_query(query)
            vec_hits = [h for h in self.vectors.search(q, n * (4 if allowed else 1)) if ok(h[0])][:n]
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            bm_hits = [h for h in self.bm25.search(query, n * (4 if allowed else 1)) if ok(h[0])][:n]

        vec_score = dict(vec_hits)
        bm_score = dict(bm_hits)
        if mode == "vector":
            ranked = vec_hits
        elif mode == "bm25":
            ranked = bm_hits
        else:
            ranked = reciprocal_rank_fusion([[i for i, _ in vec_hits], [i for i, _ in bm_hits]], self.s.rrf_k)

        results = [Retrieved(self.chunks[i], s, signals={"vector": vec_score.get(i), "bm25": bm_score.get(i)})
                   for i, s in ranked]

        use_rerank = mode == "hybrid_rerank" and self.reranker is not None and self.reranker.available
        if use_rerank and results:
            pool = results[: self.s.rerank_top_n]
            logits = self.reranker.score(query, [r.chunk.text for r in pool])
            for r, lg in zip(pool, logits):
                r.signals["rerank_logit"] = lg
                r.score = lg
                r.relevance = sigmoid(lg)
            results = sorted(pool, key=lambda r: -r.score)
        else:
            for r in results:
                r.relevance = self.lexical_relevance(query, r.chunk.text)
        return results[:top_k]

    def lexical_relevance(self, query: str, passage: str) -> float:
        """IDF-weighted share of the query terms found in the passage (0..1).

        Rare, specific words ("football", "EBITDA") weigh more than common ones
        ("won", "2022"); words that never occur in the corpus get the maximum IDF,
        so off-topic questions score low and trigger corrective RAG / abstention.
        """
        from .keyword_search import tokenize

        q = list(dict.fromkeys(tokenize(query)))
        if not q:
            return 0.0
        idf = self.bm25.idf_lookup()
        max_idf = max(idf.values(), default=1.0)
        p = set(tokenize(passage))
        weights = {t: idf.get(t, max_idf) for t in q}
        total = sum(weights.values()) or 1.0
        return sum(w for t, w in weights.items() if t in p) / total



class CompositeKnowledgeBase:
    """Shared demo corpus + a private, per-session index for uploaded files.

    Uploads never leak into other users' sessions on the public app. Results from
    the two indexes are merged by cross-encoder score (comparable logits) when the
    reranker is used, otherwise by Reciprocal Rank Fusion of the two ranked lists.
    """

    def __init__(self, base: KnowledgeBase, session: KnowledgeBase):
        self.base, self.session = base, session
        self.s = base.s
        self.reranker = base.reranker
        self.embedder = base.embedder

    @property
    def chunks(self) -> list[Chunk]:
        return self.base.chunks + self.session.chunks

    def lexical_relevance(self, query: str, passage: str) -> float:
        return self.base.lexical_relevance(query, passage)

    def documents(self) -> list[dict]:
        docs = self.base.documents()
        for d in self.session.documents():
            d["uploaded"] = True
            docs.append(d)
        return docs

    def retrieve(self, query: str, mode: str = "hybrid_rerank", top_k: int | None = None,
                 doc_filter: list[str] | None = None) -> list[Retrieved]:
        top_k = top_k or self.s.final_top_k
        if not self.session.chunks:
            return self.base.retrieve(query, mode, top_k, doc_filter)
        pool = max(top_k, self.s.rerank_top_n)
        a = self.base.retrieve(query, mode, pool, doc_filter) if self.base.chunks else []
        b = self.session.retrieve(query, mode, pool, doc_filter)
        reranked = mode == "hybrid_rerank" and self.reranker is not None and self.reranker.available
        if reranked:
            merged = sorted(a + b, key=lambda r: -r.score)
        else:
            # RRF scores are rank-based, so the #1 hit of a tiny upload index would tie with the #1 hit of
            # the corpus. Order by the corpus-calibrated relevance first and use RRF as the tie-breaker.
            by_id = {r.chunk.chunk_id: r for r in a + b}
            fused = dict(reciprocal_rank_fusion([[r.chunk.chunk_id for r in a], [r.chunk.chunk_id for r in b]],
                                                self.s.rrf_k))
            for cid, r in by_id.items():
                r.relevance = self.base.lexical_relevance(query, r.chunk.text)
                r.score = fused[cid]
            merged = sorted(by_id.values(), key=lambda r: (-round(r.relevance, 2), -r.score))
        return merged[:top_k]
