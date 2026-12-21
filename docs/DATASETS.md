# Datasets and sources (all real, public, non-synthetic)

No AI-generated data is used anywhere in this project. Every document and every benchmark question below was
written by companies, government agencies or human annotators.

## A. Included in the repository

| Data | What it is | Used for | Licence | Links |
|---|---|---|---|---|
| **FinanceBench – open-source sample** | 150 questions about U.S. public-company filings with human-written gold answers, justifications and evidence page numbers (Patronus AI, 2023) | Benchmark (`evaluation_questions.csv`) and fine-tuning data | CC BY-NC 4.0 (non-commercial) | [GitHub](https://github.com/patronus-ai/financebench) · [Hugging Face](https://huggingface.co/datasets/PatronusAI/financebench) · [Paper (arXiv 2311.11944)](https://arxiv.org/abs/2311.11944) |
| **10-K annual reports** – 3M 2018, AMD 2022, American Express 2022, Boeing 2022, PepsiCo 2022 | Original SEC filings (PDF), taken from the FinanceBench repository's `pdfs/` folder; original issuer links are in `data/corpus/metadata.json` | Knowledge corpus of the demo | Public SEC filings | [FinanceBench PDFs](https://github.com/patronus-ai/financebench/tree/main/pdfs) |

How the benchmark is built (`scripts/build_benchmark.py`): every FinanceBench question whose evidence filing is in
`data/corpus/` becomes an **answerable** item (28 questions) with the annotators' evidence page as ground truth;
10 questions about filings that are **not** indexed become **unanswerable** items, which test abstention.

## B. Downloadable with `scripts/download_datasets.py`

### U.S. Securities and Exchange Commission – EDGAR (`--sec`)
* EDGAR APIs (submissions, XBRL company facts): <https://www.sec.gov/search-filings/edgar-application-programming-interfaces>
* Developer resources: <https://www.sec.gov/developer>
* Fair-access rules (declare a User-Agent with your e-mail, ≤ 10 requests/second): <https://www.sec.gov/os/accessing-edgar-data>
* Search filings in the browser: <https://www.sec.gov/edgar/search/>

### U.S. National Institute of Standards and Technology – NIST (`--nist`, `--nist-large`)
* Cybersecurity Framework 2.0 (CSWP 29, 2024): <https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf>
* AI Risk Management Framework 1.0 (AI 100-1, 2023): <https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf>
* Generative AI Profile (AI 600-1, 2024): <https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf>
* SP 800-53 Rev. 5 controls (large, optional): <https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf>
* Publication catalogue: <https://csrc.nist.gov/publications>

NIST publications are works of the U.S. Government (not subject to copyright in the U.S.).

### BEIR information-retrieval benchmark (`--beir scifact fiqa …`)
* Repository and dataset table: <https://github.com/beir-cellar/beir>
* Hugging Face collection: <https://huggingface.co/BeIR>
* Direct downloads used by the script: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip`
  – recommended: `scifact` (5K docs, small), `fiqa` (57K financial docs), `nfcorpus`.

Run `python scripts/run_evaluation.py --beir scifact` to report standard Recall@10 / NDCG@10 / MRR for all four
retrieval configurations, which makes your results comparable to published BEIR numbers.

## C. Other useful real sources (not wired into the scripts)

| Source | Use |
|---|---|
| HotpotQA – multi-hop QA over Wikipedia: <https://hotpotqa.github.io/> · <https://huggingface.co/datasets/BeIR/hotpotqa> | Multi-document reasoning tests |
| Natural Questions (Google) – real user questions: <https://ai.google.com/research/NaturalQuestions/download> | Open-domain QA (large: ~42 GB full) |
| FiQA-2018 – financial opinion QA: <https://sites.google.com/view/fiqa/> | Financial retrieval |
| GovInfo – U.S. Government Publishing Office: <https://www.govinfo.gov/> | Official U.S. reports and documents |
| GitHub REST API – repository docs: <https://docs.github.com/en/rest/repos/repos> | Technical-documentation corpus (check each repo's licence) |

## Citation for FinanceBench
Islam, P., Kannappan, A., Kiela, D., Qian, R., Scherrer, N., & Vidgen, B. (2023). *FinanceBench: A New Benchmark
for Financial Question Answering*. arXiv:2311.11944.
