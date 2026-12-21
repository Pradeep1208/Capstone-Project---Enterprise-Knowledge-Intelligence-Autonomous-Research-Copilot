import numpy as np

from src.config import Settings
from src.embeddings import Embedder
from src.hybrid_retrieval import CompositeKnowledgeBase, KnowledgeBase, reciprocal_rank_fusion
from src.ingestion import Page
from src.keyword_search import BM25Index, tokenize
from src.vector_search import VectorIndex

DOCS = [
    "Purchases of property, plant and equipment were 1,577 million in 2018.",
    "The company sells processors, graphics cards and embedded semiconductors.",
    "Cybersecurity risk management includes identity management and access control.",
    "Dividends paid to shareholders increased during the fiscal year.",
]


def test_tokenize_fiscal_year():
    assert tokenize("FY22 revenue") == ["fiscal", "2022", "revenue"]


def test_bm25_ranks_exact_match_first():
    idx = BM25Index()
    idx.add(DOCS)
    assert idx.search("property plant equipment", 2)[0][0] == 0
    assert idx.search("zzz", 2) == []


def test_vector_index_cosine():
    v = VectorIndex()
    v.add(np.eye(3, dtype=np.float32))
    assert v.search(np.array([0, 1, 0], dtype=np.float32), 1)[0][0] == 1


def test_rrf_prefers_items_in_both_lists():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] in (1, 3) and dict(fused)[1] > dict(fused)[4]


def _kb():
    s = Settings(llm_api_key="")
    kb = KnowledgeBase(s, Embedder("lsa", backend="lsa"), None)
    kb.add_pages([Page(doc_id=f"d{i}", title=f"Doc {i}", source="test", text=t, page=1) for i, t in enumerate(DOCS)])
    return kb


def test_all_modes_return_results():
    kb = _kb()
    for mode in ("vector", "bm25", "hybrid", "hybrid_rerank"):
        hits = kb.retrieve("identity management cybersecurity", mode=mode, top_k=2)
        assert hits and hits[0].chunk.doc_id == "d2", mode


def test_doc_filter_and_session_kb():
    kb = _kb()
    hits = kb.retrieve("dividends", mode="hybrid", doc_filter=["d1"])
    assert all(h.chunk.doc_id == "d1" for h in hits)
    session = KnowledgeBase(kb.s, kb.embedder, None, fit_embedder=False)
    session.add_pages([Page(doc_id="up", title="Upload", source="upload://x", text="Quarterly dividends paid "
                                                                                  "to shareholders rose sharply.", page=1)])
    comp = CompositeKnowledgeBase(kb, session)
    ids = [h.chunk.doc_id for h in comp.retrieve("dividends paid shareholders", mode="hybrid", top_k=3)]
    assert "up" in ids and "d3" in ids
