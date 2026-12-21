"""Download the REAL public datasets used by the copilot (no synthetic data).

    python scripts/download_datasets.py --all --email you@university.edu
    python scripts/download_datasets.py --financebench --docs AMD_2022_10K BOEING_2022_10K
    python scripts/download_datasets.py --nist
    python scripts/download_datasets.py --sec --tickers MSFT AAPL NVDA --email you@university.edu
    python scripts/download_datasets.py --beir scifact fiqa

Sources
-------
* FinanceBench (Patronus AI, CC BY-NC 4.0) – 150 human-annotated Q&A pairs about
  US public-company filings, with evidence page numbers, plus the filing PDFs.
  https://github.com/patronus-ai/financebench
* SEC EDGAR (U.S. Securities and Exchange Commission) – Form 10-K annual reports.
  https://www.sec.gov/search-filings/edgar-application-programming-interfaces
  Fair-access policy: declare a User-Agent with your e-mail, <= 10 requests/second.
* NIST (U.S. National Institute of Standards and Technology) – public-domain
  technical publications (CSF 2.0, AI RMF 1.0, GenAI Profile, SP 800-53r5).
* BEIR (UKP Lab, TU Darmstadt) – retrieval benchmark datasets with relevance labels.
  https://github.com/beir-cellar/beir
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
BENCH = ROOT / "data" / "benchmarks"
BEIR_DIR = ROOT / "data" / "beir"

FINANCEBENCH_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
DEFAULT_FB_DOCS = ["AMD_2022_10K", "AMERICANEXPRESS_2022_10K", "BOEING_2022_10K", "PEPSICO_2022_10K", "3M_2018_10K"]

NIST_DOCS = {
    "NIST_CSF_2.0.pdf": ("https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
                         "NIST Cybersecurity Framework (CSF) 2.0 – CSWP 29 (2024)"),
    "NIST_AI_RMF_1.0.pdf": ("https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
                            "NIST AI Risk Management Framework 1.0 – AI 100-1 (2023)"),
    "NIST_AI_600-1_GenAI_Profile.pdf": ("https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
                                        "NIST AI 600-1 Generative AI Profile (2024)"),
}
# SP 800-53 is ~490 pages; opt-in with --nist-large
NIST_LARGE = {
    "NIST_SP_800-53r5.pdf": ("https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-53r5.pdf",
                             "NIST SP 800-53 Rev. 5 Security and Privacy Controls"),
}

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip"


def update_metadata(entries: dict[str, dict]) -> None:
    meta_path = CORPUS / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(entries)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch(url: str, dest: Path, headers: dict | None = None) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  ✓ already have {dest.name}")
        return True
    try:
        with requests.get(url, headers=headers or {"User-Agent": "EnterpriseKnowledgeCopilot/1.0"},
                          stream=True, timeout=120) as r:
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for block in r.iter_content(1 << 16):
                    f.write(block)
        print(f"  ↓ {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    except Exception as exc:
        print(f"  ✗ {url}: {exc}")
        return False


# ----------------------------------------------------------------- FinanceBench
def download_financebench(docs: list[str]) -> None:
    print("FinanceBench (questions + filing PDFs)")
    for name in ("financebench_open_source.jsonl", "financebench_document_information.jsonl"):
        fetch(f"{FINANCEBENCH_RAW}/data/{name}", BENCH / name)
    info = {}
    info_path = BENCH / "financebench_document_information.jsonl"
    if info_path.exists():
        for line in info_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            info[row["doc_name"]] = row
    entries = {}
    for doc in docs:
        if fetch(f"{FINANCEBENCH_RAW}/pdfs/{doc}.pdf", CORPUS / f"{doc}.pdf"):
            row = info.get(doc, {})
            entries[f"{doc}.pdf"] = {
                "doc_id": doc,
                "title": f"{row.get('company', doc)} {row.get('doc_period', '')} {str(row.get('doc_type', '')).upper()}".strip(),
                "source_url": row.get("doc_link") or f"https://github.com/patronus-ai/financebench/blob/main/pdfs/{doc}.pdf",
                "company": row.get("company", ""), "sector": row.get("gics_sector", ""),
                "year": row.get("doc_period", ""), "doc_type": row.get("doc_type", ""),
                "department": "Finance", "dataset": "FinanceBench (CC BY-NC 4.0)",
            }
    update_metadata(entries)


# --------------------------------------------------------------------------- NIST
def download_nist(include_large: bool = False) -> None:
    print("NIST publications (U.S. Government works, public domain in the US)")
    entries = {}
    docs = {**NIST_DOCS, **(NIST_LARGE if include_large else {})}
    for fname, (url, title) in docs.items():
        if fetch(url, CORPUS / fname):
            entries[fname] = {"doc_id": Path(fname).stem.replace(".", "_"), "title": title, "source_url": url,
                              "department": "Security & Risk", "dataset": "NIST"}
    update_metadata(entries)


# ---------------------------------------------------------------------- SEC EDGAR
def download_sec(tickers: list[str], email: str, form: str = "10-K") -> None:
    if not email or "@" not in email:
        sys.exit("SEC EDGAR requires a contact e-mail in the User-Agent: pass --email you@example.com")
    headers = {"User-Agent": f"EnterpriseKnowledgeCopilot research {email}", "Accept-Encoding": "gzip, deflate"}
    print(f"SEC EDGAR latest {form} for {', '.join(tickers)}")
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=headers, timeout=60)
    r.raise_for_status()
    cik_by_ticker = {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}
    entries = {}
    for ticker in tickers:
        cik = cik_by_ticker.get(ticker.upper())
        if not cik:
            print(f"  ✗ unknown ticker {ticker}")
            continue
        time.sleep(0.2)  # stay well below 10 requests/second
        sub = requests.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", headers=headers, timeout=60)
        sub.raise_for_status()
        recent = sub.json()["filings"]["recent"]
        for i, f in enumerate(recent["form"]):
            if f == form:
                acc = recent["accessionNumber"][i].replace("-", "")
                doc = recent["primaryDocument"][i]
                date = recent["filingDate"][i]
                url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
                fname = f"{ticker.upper()}_{date[:4]}_{form.replace('-', '')}.html"
                time.sleep(0.2)
                if fetch(url, CORPUS / fname, headers):
                    entries[fname] = {"doc_id": Path(fname).stem, "title": f"{ticker.upper()} {form} filed {date}",
                                      "source_url": url, "company": ticker.upper(), "year": date[:4],
                                      "doc_type": form, "department": "Finance", "dataset": "SEC EDGAR"}
                break
        else:
            print(f"  ✗ no recent {form} for {ticker}")
    update_metadata(entries)


# --------------------------------------------------------------------------- BEIR
def download_beir(names: list[str]) -> None:
    print("BEIR retrieval benchmarks")
    for name in names:
        zpath = BEIR_DIR / f"{name}.zip"
        if fetch(BEIR_URL.format(name=name), zpath):
            with zipfile.ZipFile(zpath) as z:
                z.extractall(BEIR_DIR)
            print(f"  ✓ extracted to data/beir/{name}/ (corpus.jsonl, queries.jsonl, qrels/test.tsv)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--all", action="store_true", help="FinanceBench + NIST + SEC (needs --email) + BEIR scifact")
    p.add_argument("--financebench", action="store_true")
    p.add_argument("--docs", nargs="*", default=DEFAULT_FB_DOCS, help="FinanceBench doc names to download")
    p.add_argument("--nist", action="store_true")
    p.add_argument("--nist-large", action="store_true", help="also download SP 800-53r5 (~490 pages)")
    p.add_argument("--sec", action="store_true")
    p.add_argument("--tickers", nargs="*", default=["MSFT", "NVDA", "JPM"])
    p.add_argument("--email", default="", help="contact e-mail for the SEC User-Agent header")
    p.add_argument("--beir", nargs="*", default=None, help="e.g. scifact fiqa nfcorpus")
    a = p.parse_args()

    CORPUS.mkdir(parents=True, exist_ok=True)
    BENCH.mkdir(parents=True, exist_ok=True)
    if a.all or a.financebench:
        download_financebench(a.docs)
    if a.all or a.nist or a.nist_large:
        download_nist(a.nist_large)
    if a.sec or (a.all and a.email):
        download_sec(a.tickers, a.email)
    if a.beir is not None or a.all:
        download_beir(a.beir or ["scifact"])
    print("Done. Next: python scripts/build_benchmark.py && python scripts/build_index.py")


if __name__ == "__main__":
    main()
