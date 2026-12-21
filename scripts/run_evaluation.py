"""Run the benchmark from the command line and save results for your report.

    python scripts/run_evaluation.py                       # retrieval: 4 configurations
    python scripts/run_evaluation.py --generation          # + end-to-end answers (needs LLM_API_KEY)
    python scripts/run_evaluation.py --chunking            # fixed vs recursive chunking
    python scripts/run_evaluation.py --beir scifact        # standard BEIR retrieval benchmark

Results are written to data/results/ as CSV/JSON (with the settings used).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import BENCHMARK_DIR, CORPUS_DIR, RESULTS_DIR, get_settings  # noqa: E402
from src.embeddings import Embedder  # noqa: E402
from src.evaluation import (evaluate_generation, evaluate_retrieval, load_benchmark, ndcg_at_k,  # noqa: E402
                            recall_at_k, reciprocal_rank)
from src.hybrid_retrieval import MODES, KnowledgeBase  # noqa: E402
from src.ingestion import load_directory  # noqa: E402
from src.pipeline import build_knowledge_base, build_orchestrator  # noqa: E402
from src.reranker import Reranker  # noqa: E402


def stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def run_beir(name: str, settings, max_queries: int = 200) -> None:
    """Evaluate the retrievers on a BEIR dataset (doc-level qrels)."""
    from src.chunking import Chunk

    root = Path(__file__).resolve().parent.parent / "data" / "beir" / name
    if not root.exists():
        sys.exit(f"Run: python scripts/download_datasets.py --beir {name}")
    corpus = pd.read_json(root / "corpus.jsonl", lines=True, dtype={"_id": str})
    queries = pd.read_json(root / "queries.jsonl", lines=True, dtype={"_id": str})
    qrels = pd.read_csv(root / "qrels" / "test.tsv", sep="\t", dtype=str)
    qrels = qrels[qrels["score"].astype(int) > 0]
    rel = qrels.groupby("query-id")["corpus-id"].apply(set).to_dict()
    corpus = corpus.rename(columns={"_id": "did"})
    queries = queries.rename(columns={"_id": "qid"})
    queries = queries[queries["qid"].isin(rel)].head(max_queries)

    kb = KnowledgeBase(settings, Embedder(settings.embedding_model), Reranker(settings.reranker_model))
    chunks = [Chunk(chunk_id=r.did, doc_id=r.did, title=str(r.title or ""), source=name, text=str(r.text))
              for r in corpus.itertuples()]
    texts = [kb._embed_text(c) for c in chunks]
    kb.embedder.fit(texts)
    print(f"Embedding {len(chunks)} BEIR documents with {kb.embedder.name}…")
    kb.vectors.add(kb.embedder.embed_documents(texts))
    kb.bm25.add(texts)
    kb.chunks = chunks
    rows = []
    for mode in MODES:
        for q in queries.itertuples():
            ranked = [h.chunk.doc_id for h in kb.retrieve(q.text, mode=mode, top_k=10)]
            r = rel[q.qid]
            rows.append({"mode": mode, "Recall@10": recall_at_k(ranked, r, 10),
                         "NDCG@10": ndcg_at_k(ranked, r, 10), "MRR": reciprocal_rank(ranked, r)})
    summary = pd.DataFrame(rows).groupby("mode").mean().round(3)
    print(summary)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(RESULTS_DIR / f"beir_{name}_{stamp()}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="*", default=list(MODES))
    ap.add_argument("--generation", action="store_true")
    ap.add_argument("--chunking", action="store_true")
    ap.add_argument("--beir", default=None)
    args = ap.parse_args()
    settings = get_settings()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.beir:
        run_beir(args.beir, settings)
        return

    items = load_benchmark(BENCHMARK_DIR / "evaluation_questions.csv")
    kb = build_knowledge_base(settings)
    print(f"Embedding: {kb.embedder.name} | reranker available: {bool(kb.reranker and kb.reranker.available)}")
    summary, per_q = evaluate_retrieval(kb, items, args.modes)
    print("\nRetrieval results (page-level relevance)\n", summary.to_string())
    ts = stamp()
    summary.to_csv(RESULTS_DIR / f"retrieval_summary_{ts}.csv")
    per_q.to_csv(RESULTS_DIR / f"retrieval_per_question_{ts}.csv", index=False)

    if args.chunking:
        pages = load_directory(CORPUS_DIR)
        out = {}
        for strategy in ("fixed", "recursive"):
            s2 = replace(settings, chunk_strategy=strategy)
            kb2 = KnowledgeBase(s2, kb.embedder, None)
            kb2.add_pages(pages)
            sm, _ = evaluate_retrieval(kb2, items, ["hybrid"])
            out[strategy] = sm.loc["hybrid"]
            print(f"chunking={strategy}: {len(kb2.chunks)} chunks")
        cmp = pd.DataFrame(out).T
        print("\nChunking comparison (hybrid retrieval)\n", cmp.to_string())
        cmp.to_csv(RESULTS_DIR / f"chunking_{ts}.csv")

    if args.generation:
        orch = build_orchestrator(kb, settings)
        if not orch.llm.enabled:
            print("\n(No LLM_API_KEY set – generation is evaluated in extractive mode.)")
        gsum, gdf = evaluate_generation(orch, items)
        print("\nGeneration results\n", json.dumps(gsum, indent=2))
        gdf.to_csv(RESULTS_DIR / f"generation_per_question_{ts}.csv", index=False)
        (RESULTS_DIR / f"generation_summary_{ts}.json").write_text(json.dumps(gsum, indent=2))

    (RESULTS_DIR / f"settings_{ts}.json").write_text(
        json.dumps({k: v for k, v in asdict(settings).items() if "key" not in k}, indent=2))


if __name__ == "__main__":
    main()
