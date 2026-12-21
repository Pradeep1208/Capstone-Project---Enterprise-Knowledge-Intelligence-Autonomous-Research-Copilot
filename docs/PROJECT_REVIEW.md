# Project review – proposal, notes and system diagram

Reviewed: *Capstone Project Proposal* (26 Oct 2026), the two planning notes, and the 8-stage architecture diagram.

## 1. Overall verdict
The proposal is well scoped for an MSc capstone. Its strongest decisions are (a) treating fine-tuning as an
optional experiment rather than a dependency, (b) comparing vector-only vs hybrid vs hybrid + reranker on a fixed
benchmark, and (c) promising numerical targets only after a baseline is measured. The implementation in this
repository follows those decisions.

## 2. Objective-by-objective check

| Proposal objective | Status in this code | Where |
|---|---|---|
| Ingest PDF, DOCX, TXT, HTML, Markdown, CSV, JSON with metadata | Done (title, source URL, page/section, file type, fingerprint, company, year, department) | `src/ingestion.py` |
| Compare fixed, recursive and/or semantic chunking | Fixed and recursive done, compared by `run_evaluation.py --chunking`; semantic chunking left as an extension | `src/chunking.py` |
| Vector + keyword indexes, hybrid fusion | Done – BM25 + bge-small, Reciprocal Rank Fusion (k = 60) | `src/hybrid_retrieval.py` |
| Reranking stage | Done – ms-marco-MiniLM-L-6-v2 cross-encoder on the top 30 fused candidates | `src/reranker.py` |
| RAG with citations and insufficient-evidence fallback | Done – numbered sources, [n] citations, abstain message | `src/rag_orchestrator.py` |
| Corrective retrieval loop (rewrite + one retry) | Done – relevance check, LLM or heuristic rewrite, re-judged against the original question | `src/rag_orchestrator.py` |
| Evaluate vector-only vs hybrid vs hybrid + reranker | Done – Recall/Precision/NDCG/Hit@K, MRR, P50/P95 latency; in the app and CLI | `src/evaluation.py` |
| Generation metrics: correctness, faithfulness, citation correctness, unsupported-answer rate, tokens | Done (numeric match + token-F1, sentence support, invalid-citation rate, abstain rates, tokens) | `src/evaluation.py` |
| LoRA/QLoRA only if feasible | Data preparation done on real FinanceBench answers (test questions excluded); QLoRA script provided for a GPU | `finetuning/` |
| Streamlit UI + deployment with secrets | Done – ChatGPT-style chat, attachments, sources, trace, export, evaluation page | `app.py`, `README.md` |
| Security: file limits, no secret commits, prompt-injection guard, provider disclosure | Done – 25 MB limit, git-ignored secrets, untrusted-source prompt rule, HTML escaping, session-only uploads | `app.py`, `src/llm.py` |

## 3. Review of the system diagram
The 8-stage top-down diagram is clear and matches the proposal. Four additions make it a better research
diagram; they are drawn in the app's **🧭 Architecture** page:

1. **Evaluation module** beside the main path (it measures the system; it is not in the answer path).
2. **Explicit corrective-RAG loop**: relevance check → *weak* → rewrite → retrieve again → *still weak* → abstain.
3. **Abstain path** going straight to the UI with the closest sources, so "no answer" is a designed outcome.
4. **Session uploads** as a separate, private index merged at query time (important for a public demo).

## 4. Comments on the planning notes
* The notes list SQL, Git, tickets, e-mail and web connectors and a production stack (API gateway, Kubernetes,
  Redis, MLflow, pgvector/Qdrant/OpenSearch). These are good *future work* items but out of scope for a
  10-week capstone on Streamlit Community Cloud. The code keeps clean interfaces (`VectorIndex.add/search`,
  `LLMClient`) so any of them can be swapped in later.
* The notes suggest 300–500 benchmark questions; the proposal says 100–200 first. Start with the 38 real
  FinanceBench items bundled here, then add hand-verified questions on your own corpus (same CSV columns).
* "Fine-tuning teaches behaviour, RAG provides knowledge" (notes §5.7) is exactly right and is how the
  `finetuning/` package is designed: it trains answer format and citation style, never facts.

## 5. Risks and how the code handles them

| Risk | Mitigation |
|---|---|
| Free hosting has limited memory/CPU | ONNX models (no PyTorch), small corpus, pre-built index committed to Git |
| Embedding model cannot be downloaded | Automatic LSA (TF-IDF + SVD) fallback – app still runs, sidebar shows the backend |
| No LLM key / rate limits | Extractive answer mode; per-user key field; any OpenAI-compatible provider |
| Hallucinated numbers | Numeric support check flags numbers not present in the cited sources |
| Prompt injection in documents | Sources wrapped as untrusted data; HTML-escaped rendering |
| One user's upload visible to others | Per-session upload index, never written to disk |
| Benchmark leakage into fine-tuning | `prepare_sft_data.py` excludes every benchmark question |

## 6. What to write in the report (suggested experiments)
1. Retrieval table: four configurations × Recall@5, NDCG@5, MRR, P95 latency (FinanceBench, page-level).
2. Same table on BEIR SciFact for comparability with published results.
3. Chunking: fixed vs recursive (and chunk size 800/1200/1600).
4. Corrective RAG on/off: abstain rate on answerable vs unanswerable questions (precision of abstention).
5. Generation: numeric answer correctness and faithfulness, base model vs QLoRA model (if trained).
6. Error analysis of 10 failures (table extraction, wrong fiscal year, multi-page evidence).
