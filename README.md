# ✨ Enterprise Knowledge Intelligence & Autonomous Research Copilot

MSc Data Science capstone – Pradeep Singh Yadav, University of Europe for Applied Sciences (Potsdam).

A ChatGPT-style research assistant that answers questions over enterprise documents with **hybrid retrieval
(BM25 + vectors, Reciprocal Rank Fusion), a cross-encoder reranker, Corrective RAG, verified citations** and a
**built-in evaluation benchmark** that compares vector-only, BM25, hybrid and hybrid + reranker retrieval.

The demo corpus and benchmark use **real public data only** – U.S. company 10-K filings and human-annotated
questions from FinanceBench, plus optional SEC EDGAR filings, NIST publications and BEIR benchmarks.
See [`docs/DATASETS.md`](docs/DATASETS.md) for every source and licence.

---

## 1. What is inside

```
enterprise-knowledge-copilot/
├── app.py                        Streamlit app (chat, knowledge base, evaluation, architecture)
├── requirements.txt              runtime dependencies (no PyTorch – ONNX models via fastembed)
├── .streamlit/config.toml        dark ChatGPT-like theme, 25 MB upload limit
├── .streamlit/secrets.toml.example   template for your LLM key (copy → secrets.toml)
├── src/
│   ├── config.py                 all settings (overridable via env vars / Streamlit secrets)
│   ├── ingestion.py              PDF/DOCX/TXT/MD/HTML/CSV/JSON → cleaned pages + metadata
│   ├── chunking.py               fixed vs recursive chunking (never crosses a page)
│   ├── embeddings.py             bge-small-en-v1.5 (ONNX) with automatic LSA fallback
│   ├── vector_search.py          cosine-similarity index
│   ├── keyword_search.py         BM25 on a sparse matrix
│   ├── hybrid_retrieval.py       knowledge base, RRF fusion, reranking, per-session uploads
│   ├── reranker.py               ms-marco-MiniLM-L-6-v2 cross-encoder
│   ├── rag_orchestrator.py       condense → retrieve → relevance check → rewrite/retry → answer/abstain
│   ├── llm.py                    any OpenAI-compatible API (Groq, OpenAI, Ollama, vLLM…)
│   ├── citation_verifier.py      citation validity + lexical and numeric support per sentence
│   ├── evaluation.py             Recall/Precision/MRR/NDCG@K, answer correctness, faithfulness, latency
│   └── pipeline.py               wires everything together
├── scripts/
│   ├── download_datasets.py      FinanceBench, SEC EDGAR, NIST, BEIR downloaders
│   ├── build_benchmark.py        FinanceBench → data/benchmarks/evaluation_questions.csv
│   ├── build_index.py            pre-computes the index so the deployed app starts fast
│   └── run_evaluation.py         CLI benchmark (retrieval, generation, chunking, BEIR)
├── finetuning/                   OPTIONAL QLoRA work package (GPU only)
├── data/
│   ├── corpus/                   5 real 10-K PDFs (3M, AMD, American Express, Boeing, PepsiCo) + metadata.json
│   ├── benchmarks/               FinanceBench files + evaluation_questions.csv (38 questions)
│   └── index/                    chunks.jsonl (+ embeddings.npy after you run build_index.py)
├── tests/                        17 unit tests (pytest)
└── docs/                         PROJECT_REVIEW.md, DATASETS.md
```

---

## 2. Run it on your computer (step by step)

**Python version:** use **Python 3.13** (tested). Python 3.12 also works. Python 3.14/3.15 are newer, but some
ML wheels lag behind new Python releases, so 3.13 is the safe choice for both your laptop and Streamlit Cloud.

### Step 1 – Install Python and Git
* Python 3.13: <https://www.python.org/downloads/> (Windows: tick **"Add python.exe to PATH"**)
* Git: <https://git-scm.com/downloads>

### Step 2 – Open a terminal in the project folder
```bash
cd enterprise-knowledge-copilot
```

### Step 3 – Create and activate a virtual environment
```bash
# macOS / Linux
python3.13 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 4 – Install the dependencies
```bash
pip install --upgrade pip
pip install -r requirements-dev.txt
```

### Step 5 – (Optional) download more real data
The repo already contains 5 FinanceBench 10-K PDFs and the benchmark. To add more:
```bash
python scripts/download_datasets.py --nist                                   # NIST CSF 2.0, AI RMF, GenAI profile
python scripts/download_datasets.py --sec --tickers MSFT NVDA --email you@uni.de   # latest 10-K from SEC EDGAR
python scripts/download_datasets.py --financebench --docs ADOBE_2022_10K     # more FinanceBench filings
python scripts/download_datasets.py --beir scifact                           # BEIR benchmark (for the CLI eval)
python scripts/build_benchmark.py                                            # refresh evaluation_questions.csv
```
SEC EDGAR requires a real contact e-mail in the User-Agent header and at most 10 requests/second – the script
handles both. Keep the deployed corpus small (≈5–10 documents).

### Step 6 – Add your LLM key (free option: Groq)
1. Create a free key at <https://console.groq.com/keys>.
2. Copy the template and paste your key:
   ```bash
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml     # Windows: copy .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```
   ```toml
   LLM_API_KEY = "gsk_..."
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "openai/gpt-oss-120b"
   ```
   `secrets.toml` is git-ignored – it will never be pushed to GitHub.

Without a key the app still works in **extractive mode** (it shows the best-matching cited sentences instead of a
generated answer). Users can also paste their own key in the sidebar (stored only in their session).

### Step 7 – Build the search index (first time, ~2–5 minutes on CPU)
```bash
python scripts/build_index.py
```
This downloads the ONNX embedding model (~70 MB) and writes `data/index/embeddings.npy`. Re-run it whenever you
change the files in `data/corpus/`. (Use `--force` to rebuild from scratch.)

### Step 8 – Start the app
```bash
streamlit run app.py
```
Open <http://localhost:8501>. You get a ChatGPT-style interface:
* **💬 Chat** – ask questions, click a suggestion, attach files with **＋** in the input box, follow-up questions
  keep context, every answer shows citation pills, a verification badge, sources and the reasoning trace.
* **📚 Knowledge base** – documents, uploads, and a side-by-side comparison of the four retrievers.
* **📊 Evaluation** – run the benchmark in the browser (Recall@K, Precision@K, MRR, NDCG, latency).
* **🧭 Architecture** – the system diagram and module map.

### Step 9 – Run the tests and the benchmark
```bash
pytest -q                                         # 17 unit tests
python scripts/run_evaluation.py                  # retrieval: vector vs BM25 vs hybrid vs hybrid+rerank
python scripts/run_evaluation.py --chunking       # fixed vs recursive chunking
python scripts/run_evaluation.py --generation     # end-to-end answers (uses your LLM key)
python scripts/run_evaluation.py --beir scifact   # standard BEIR retrieval benchmark
```
Results (CSV/JSON + the settings used) are saved in `data/results/` for your report.

---

## 3. Deploy on Streamlit Community Cloud (streamlit.app)

### Step 1 – Put the project on GitHub
```bash
git init
git add .
git commit -m "Enterprise Knowledge Copilot"
git branch -M main
git remote add origin https://github.com/<your-username>/enterprise-knowledge-copilot.git
git push -u origin main
```
Make sure `data/index/embeddings.npy` (from Step 7) is committed – then the cloud app starts in seconds instead
of re-embedding the corpus. Check that `.streamlit/secrets.toml` was **not** committed (`git status`).

### Step 2 – Create the app
1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/enterprise-knowledge-copilot`, Branch: `main`, Main file path: `app.py`.
4. Choose a custom subdomain, e.g. `pradeep-research-copilot` → `https://pradeep-research-copilot.streamlit.app`.

### Step 3 – Advanced settings (important)
* **Python version: 3.13.** Community Cloud ignores `runtime.txt`; the version can only be chosen here, and it
  cannot be changed later without deleting and redeploying the app.
* **Secrets:** paste the same lines as your local `secrets.toml`:
  ```toml
  LLM_API_KEY = "gsk_..."
  LLM_BASE_URL = "https://api.groq.com/openai/v1"
  LLM_MODEL = "openai/gpt-oss-120b"
  ```

### Step 4 – Deploy
Click **Deploy**. The first build installs the requirements and downloads the ONNX models (a few minutes).
Watch the log in the lower-right "Manage app" panel. Afterwards every `git push` redeploys automatically.

### Troubleshooting
| Symptom | Fix |
|---|---|
| Build fails on a package | Check the Python version is 3.13 in app settings; delete & redeploy to change it. |
| "Embeddings: LSA fallback" in the sidebar | The ONNX model could not be downloaded; reboot the app. The fallback still works. |
| First start very slow | You did not commit `data/index/embeddings.npy` – run `python scripts/build_index.py` and push. |
| App sleeps after inactivity | Normal on the free tier – open the URL and click "wake up". |
| LLM errors / rate limit | Free-tier limits; the app falls back to an extractive answer. Try a smaller model such as `openai/gpt-oss-20b`. |
| Memory errors | Keep the corpus small, avoid `--nist-large`, use `bge-small` embeddings. |

---

## 4. Configuration (secrets / environment variables)

| Name | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | – | Key for any OpenAI-compatible endpoint (blank = extractive mode) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | OpenAI: `https://api.openai.com/v1`, Ollama: `http://localhost:11434/v1` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | model name at that endpoint (also your fine-tuned model) |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | any fastembed text-embedding model |
| `RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | any fastembed cross-encoder |
| `RELEVANCE_THRESHOLD` | `0.30` | corrective-RAG threshold without reranker (IDF-weighted term coverage) |
| `RERANK_THRESHOLD` | `0.10` | corrective-RAG threshold with reranker (sigmoid of cross-encoder score) |

---

## 5. Security notes
* Secrets live only in Streamlit secrets / your local `secrets.toml`.
* Uploaded files are indexed **only in the uploader's browser session** and never written to disk.
* Retrieved text is treated as untrusted: the prompt tells the model to ignore instructions in sources, and all
  model/source text is HTML-escaped before rendering.
* When a hosted LLM is used, the question and retrieved passages are sent to that provider – only use public or
  approved documents in the public demo.

## 6. Limitations
* PDF tables are extracted as text; some numbers lose their column header.
* The citation verifier is a transparent heuristic; a "supported" sentence is not proof of correctness.
* The bundled benchmark (38 FinanceBench questions) is a starting point – extend it to 100–200 verified questions
  as planned in the proposal by adding rows to `evaluation_questions.csv`.

## 7. References
Lewis et al. (2020) RAG · Karpukhin et al. (2020) DPR · Robertson & Zaragoza (2009) BM25 · Cormack et al. (2009)
Reciprocal Rank Fusion · Yan et al. (2024) Corrective RAG · Hu et al. (2021) LoRA · Dettmers et al. (2023) QLoRA ·
Islam et al. (2023) FinanceBench · Thakur et al. (2021) BEIR.
