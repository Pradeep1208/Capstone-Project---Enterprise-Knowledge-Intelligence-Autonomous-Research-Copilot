"""Build data/benchmarks/evaluation_questions.csv from FinanceBench (human-annotated).

* Questions whose evidence document is in data/corpus  -> answerable=True,
  expected (document, page) taken from the annotators' evidence page numbers.
* A sample of questions about filings that are NOT in the corpus -> answerable=False.
  These are real questions, so they test whether the copilot abstains instead of
  hallucinating when the evidence is missing.

You can append your own hand-verified questions to the CSV (same columns).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.config import BENCHMARK_DIR, CORPUS_DIR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unanswerable", type=int, default=10, help="how many out-of-corpus questions to add")
    args = ap.parse_args()

    qpath = BENCHMARK_DIR / "financebench_open_source.jsonl"
    if not qpath.exists():
        sys.exit("Run: python scripts/download_datasets.py --financebench first")
    df = pd.read_json(qpath, lines=True)
    meta = json.loads((CORPUS_DIR / "metadata.json").read_text()) if (CORPUS_DIR / "metadata.json").exists() else {}
    in_corpus = {v.get("doc_id", Path(k).stem) for k, v in meta.items()} | {p.stem for p in CORPUS_DIR.glob("*.pdf")}

    rows = []
    for _, r in df.iterrows():
        ev = r["evidence"] or []
        docs = [e["evidence_doc_name"] if "evidence_doc_name" in e else e.get("doc_name", r["doc_name"]) for e in ev]
        pages = [int(e["evidence_page_num"]) + 1 for e in ev]  # FinanceBench pages are 0-indexed
        rows.append({
            "question_id": r["financebench_id"],
            "question": r["question"],
            "expected_answer": r["answer"],
            "expected_document_id": ";".join(docs),
            "expected_page": ";".join(map(str, pages)),
            "expected_passage": (ev[0]["evidence_text"][:400].replace("\n", " ") if ev else ""),
            "question_type": r["question_reasoning"] if pd.notna(r["question_reasoning"]) else r["question_type"],
            "company": r["company"],
            "doc_name": r["doc_name"],
            "answerable": r["doc_name"] in in_corpus,
            "source_dataset": "FinanceBench (Patronus AI, CC BY-NC 4.0)",
        })
    out = pd.DataFrame(rows)
    answerable = out[out.answerable]
    unanswerable = out[~out.answerable].sample(min(args.unanswerable, (~out.answerable).sum()), random_state=7).copy()
    unanswerable["expected_document_id"] = ""
    unanswerable["expected_page"] = ""
    unanswerable["question_type"] = "Unanswerable (document not in corpus)"
    final = pd.concat([answerable, unanswerable], ignore_index=True)
    dest = BENCHMARK_DIR / "evaluation_questions.csv"
    final.to_csv(dest, index=False)
    print(f"Wrote {dest}: {len(answerable)} answerable + {len(unanswerable)} unanswerable questions")


if __name__ == "__main__":
    main()
