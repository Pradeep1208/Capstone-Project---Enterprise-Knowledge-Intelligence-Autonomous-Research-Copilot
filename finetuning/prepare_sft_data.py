"""Build an instruction-tuning dataset (JSONL) from FinanceBench's human-written answers.

Each example = instruction + evidence context (annotator-selected page text) + human answer
with justification, formatted with [1] citations like the RAG system prompt expects.

Questions used in data/benchmarks/evaluation_questions.csv are EXCLUDED, so the fine-tuned
model is never trained on the test set.

    python finetuning/prepare_sft_data.py
    -> finetuning/sft_train.jsonl, finetuning/sft_val.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "data" / "benchmarks"
OUT = Path(__file__).resolve().parent

SYSTEM = ("You are an enterprise research copilot. Answer ONLY from the numbered sources, cite every factual "
          "sentence like [1], quote figures exactly with units, and say what is missing if evidence is insufficient.")


def main(val_share: float = 0.15, seed: int = 13) -> None:
    df = pd.read_json(BENCH / "financebench_open_source.jsonl", lines=True)
    test_ids = set(pd.read_csv(BENCH / "evaluation_questions.csv")["question_id"])
    df = df[~df["financebench_id"].isin(test_ids)]
    examples = []
    for _, r in df.iterrows():
        ev = r["evidence"] or []
        if not ev:
            continue
        sources = "\n\n".join(f'<source id="{i}" title="{r["doc_name"]}" location="p. {e["evidence_page_num"] + 1}">\n'
                              f'{e["evidence_text"][:3500]}\n</source>' for i, e in enumerate(ev[:3], start=1))
        answer = str(r["answer"]).strip()
        just = str(r["justification"]).strip() if pd.notna(r["justification"]) else ""
        response = f"{answer} [1]" + (f"\n\nHow this was derived: {just} [1]" if just and just != "nan" else "")
        examples.append({"messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {r['question']}"},
            {"role": "assistant", "content": response},
        ], "id": r["financebench_id"]})
    random.Random(seed).shuffle(examples)
    n_val = max(1, int(len(examples) * val_share))
    for name, part in (("sft_val.jsonl", examples[:n_val]), ("sft_train.jsonl", examples[n_val:])):
        with open(OUT / name, "w", encoding="utf-8") as f:
            for ex in part:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"train={len(examples) - n_val}  val={n_val}  (excluded {len(test_ids)} benchmark questions)")


if __name__ == "__main__":
    main()
