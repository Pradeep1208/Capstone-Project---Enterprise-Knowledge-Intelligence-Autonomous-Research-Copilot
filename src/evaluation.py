"""Evaluation: retrieval metrics, answer metrics, latency and the benchmark runner.

Relevance is judged at page level: a retrieved chunk counts as relevant when its
(document, page) pair is one of the expected evidence locations in the
benchmark. Ranked chunk lists are de-duplicated to (document, page) before the
metrics are computed, so two chunks from the same page are not double-counted.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .citation_verifier import normalise_number, numbers_in

# ----------------------------------------------------------------- retrieval
def recall_at_k(ranked: list, relevant: set, k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def precision_at_k(ranked: list, relevant: set, k: int) -> float:
    return sum(1 for r in ranked[:k] if r in relevant) / k if k else 0.0


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list, relevant: set, k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal else 0.0


def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


# -------------------------------------------------------------------- answers
_TOK = re.compile(r"\w+")


def token_f1(prediction: str, reference: str) -> float:
    p = [t.lower() for t in _TOK.findall(prediction)]
    r = [t.lower() for t in _TOK.findall(reference)]
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def numeric_match(prediction: str, reference: str, tol: float = 0.01) -> bool | None:
    """True if a number in the reference appears in the prediction (±1 %). None if no numbers."""
    ref_nums = [float(n) for n in numbers_in(reference) if _is_float(n)]
    if not ref_nums:
        return None
    pred_nums = [float(n) for n in numbers_in(prediction) if _is_float(n)]
    return any(abs(p - r) <= tol * max(1.0, abs(r)) for r in ref_nums for p in pred_nums)


def _is_float(s: str) -> bool:
    try:
        float(normalise_number(s))
        return True
    except ValueError:
        return False


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


# ----------------------------------------------------------------- benchmark
@dataclass
class BenchmarkItem:
    question_id: str
    question: str
    expected_answer: str
    relevant: set              # {(doc_id, page)}
    question_type: str
    answerable: bool


def load_benchmark(path: Path) -> list[BenchmarkItem]:
    df = pd.read_csv(path).fillna("")
    items = []
    for _, row in df.iterrows():
        rel = set()
        docs = str(row["expected_document_id"]).split(";")
        pages = str(row["expected_page"]).split(";")
        for d, p in zip(docs, pages):
            if d and str(p).strip():
                rel.add((d.strip(), int(float(p))))
        items.append(BenchmarkItem(str(row["question_id"]), str(row["question"]), str(row["expected_answer"]),
                                   rel, str(row.get("question_type", "")),
                                   str(row.get("answerable", "True")).lower() in ("true", "1", "yes")))
    return items


def _ranked_pages(hits) -> list[tuple[str, int]]:
    seen, out = set(), []
    for h in hits:
        key = (h.chunk.doc_id, h.chunk.page)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def evaluate_retrieval(kb, items: list[BenchmarkItem], modes: list[str], k_values=(1, 3, 5, 10),
                       progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary per mode, per-question rows)."""
    rows = []
    answerable = [it for it in items if it.answerable and it.relevant]
    max_k = max(k_values)
    total = len(modes) * len(answerable)
    done = 0
    for mode in modes:
        for it in answerable:
            t0 = time.perf_counter()
            hits = kb.retrieve(it.question, mode=mode, top_k=max_k * 2)
            ms = (time.perf_counter() - t0) * 1000
            ranked = _ranked_pages(hits)
            row = {"mode": mode, "question_id": it.question_id, "question_type": it.question_type,
                   "latency_ms": ms, "MRR": reciprocal_rank(ranked, it.relevant)}
            for k in k_values:
                row[f"Recall@{k}"] = recall_at_k(ranked, it.relevant, k)
                row[f"Precision@{k}"] = precision_at_k(ranked, it.relevant, k)
                row[f"NDCG@{k}"] = ndcg_at_k(ranked, it.relevant, k)
                row[f"Hit@{k}"] = hit_at_k(ranked, it.relevant, k)
            rows.append(row)
            done += 1
            if progress:
                progress(done / total, f"{mode}: {it.question_id}")
    per_q = pd.DataFrame(rows)
    if per_q.empty:
        return per_q, per_q
    metric_cols = [c for c in per_q.columns if c not in ("mode", "question_id", "question_type", "latency_ms")]
    summary = per_q.groupby("mode")[metric_cols].mean()
    summary["P50 latency (ms)"] = per_q.groupby("mode")["latency_ms"].median()
    summary["P95 latency (ms)"] = per_q.groupby("mode")["latency_ms"].quantile(0.95)
    summary["questions"] = per_q.groupby("mode").size()
    order = [m for m in modes if m in summary.index]
    return summary.loc[order].round(3), per_q


def evaluate_generation(orchestrator, items: list[BenchmarkItem], mode: str = "hybrid_rerank",
                        progress=None) -> tuple[dict, pd.DataFrame]:
    """End-to-end: answer correctness, faithfulness, citation validity, abstention, latency, tokens."""
    rows = []
    for i, it in enumerate(items, start=1):
        res = orchestrator.answer(it.question, mode=mode)
        ver = res.verification
        nm = numeric_match(res.answer, it.expected_answer)
        rows.append({
            "question_id": it.question_id, "answerable": it.answerable, "abstained": res.plan.abstain,
            "token_f1": token_f1(res.answer, it.expected_answer),
            "numeric_match": nm,
            "faithfulness": ver.faithfulness if ver else None,
            "citation_coverage": ver.citation_coverage if ver else None,
            "invalid_citations": len(ver.invalid_citations) if ver else 0,
            "latency_ms": res.latency_ms,
            "prompt_tokens": res.plan.usage.prompt_tokens,
            "completion_tokens": res.plan.usage.completion_tokens,
            "answer": res.answer[:500],
        })
        if progress:
            progress(i / len(items), it.question_id)
    df = pd.DataFrame(rows)
    ans = df[df.answerable]
    unans = df[~df.answerable]
    nm = ans["numeric_match"].dropna()
    summary = {
        "questions": len(df),
        "answer_correctness_numeric": float(nm.astype(float).mean()) if len(nm) else None,
        "answer_token_f1": float(ans["token_f1"].mean()) if len(ans) else None,
        "faithfulness": float(df["faithfulness"].dropna().mean()) if df["faithfulness"].notna().any() else None,
        "citation_coverage": float(df["citation_coverage"].dropna().mean()) if df["citation_coverage"].notna().any() else None,
        "invalid_citation_rate": float((df["invalid_citations"] > 0).mean()),
        "abstain_rate_answerable": float(ans["abstained"].mean()) if len(ans) else None,
        "abstain_rate_unanswerable": float(unans["abstained"].mean()) if len(unans) else None,
        "p50_latency_ms": percentile(df["latency_ms"].tolist(), 50),
        "p95_latency_ms": percentile(df["latency_ms"].tolist(), 95),
        "avg_tokens_per_query": float((df["prompt_tokens"] + df["completion_tokens"]).mean()),
    }
    return summary, df
