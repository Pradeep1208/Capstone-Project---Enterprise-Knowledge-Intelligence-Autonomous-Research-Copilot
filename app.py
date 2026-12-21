"""Enterprise Knowledge Intelligence & Autonomous Research Copilot – Streamlit app.

Run locally:   streamlit run app.py
Deploy:        Streamlit Community Cloud -> New app -> this repo -> app.py
"""
from __future__ import annotations

import html
import threading
import re
import time
import uuid
from dataclasses import replace
from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import BENCHMARK_DIR, MAX_UPLOAD_MB, RESULTS_DIR, SUPPORTED_EXTENSIONS, Settings, get_settings
from src.evaluation import evaluate_generation, evaluate_retrieval, load_benchmark
from src.hybrid_retrieval import MODES, CompositeKnowledgeBase, KnowledgeBase
from src.ingestion import parse_bytes
from src.llm import LLMClient
from src.pipeline import build_knowledge_base
from src.rag_orchestrator import RAGOrchestrator

st.set_page_config(page_title="Research Copilot", page_icon="✨", layout="centered",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# ChatGPT-style look
# --------------------------------------------------------------------------- #
st.markdown("""
<style>
header[data-testid="stHeader"] {background: transparent;}
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 50rem; padding-top: 1.5rem; padding-bottom: 7rem;}
section[data-testid="stSidebar"] {background-color: #171717; border-right: 1px solid #2a2a2a;}
section[data-testid="stSidebar"] .stButton button {justify-content: flex-start; text-align: left; width: 100%;
    border-radius: 0.6rem; padding: 0.35rem 0.7rem; font-size: 0.92rem;}
/* assistant messages: no bubble, like ChatGPT */
[data-testid="stChatMessage"] {background: transparent; padding: 0.4rem 0;}
/* user messages: right-aligned grey bubble, no avatar */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {flex-direction: row-reverse;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] {display: none;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
    background: #303030; border-radius: 1.4rem; padding: 0.6rem 1.1rem; max-width: 75%; margin-left: auto; flex: 0 1 auto;}
[data-testid="stChatInput"] {border-radius: 1.6rem !important;}
[data-testid="stChatInput"] textarea {font-size: 1rem;}
.hero {text-align: center; margin: 14vh 0 1.5rem 0;}
.hero h1 {font-size: 2rem; font-weight: 600; letter-spacing: -0.02em;}
.hero p {color: #9b9b9b;}
.cite {display: inline-block; background: #3a3a3a; color: #d1d1d1; border-radius: 0.6rem; padding: 0 0.42rem;
       font-size: 0.72rem; margin: 0 0.08rem; vertical-align: 0.15rem; font-weight: 600;}
.src-card {border: 1px solid #333; border-radius: 0.8rem; padding: 0.6rem 0.8rem; margin-bottom: 0.5rem; background: #1c1c1c;}
.src-head {font-size: 0.86rem; font-weight: 600;}
.src-meta {font-size: 0.75rem; color: #9b9b9b;}
.src-text {font-size: 0.8rem; color: #c8c8c8; white-space: pre-wrap; max-height: 11rem; overflow-y: auto; margin-top: 0.35rem;}
.badge {display: inline-block; font-size: 0.72rem; padding: 0.1rem 0.5rem; border-radius: 1rem; margin-right: 0.3rem;
        border: 1px solid #3a3a3a; color: #bdbdbd;}
.badge.ok {border-color: #1f6f54; color: #4fd1a5;}
.badge.warn {border-color: #7a5b16; color: #f2c14e;}
.small-muted {font-size: 0.78rem; color: #8e8e8e;}
div[data-testid="column"] .stButton button {height: 100%; text-align: left; border-radius: 1rem; border: 1px solid #3a3a3a;
       background: transparent; padding: 0.8rem 1rem; color: #d6d6d6;}
</style>
""", unsafe_allow_html=True)

SUGGESTIONS = [  # real questions from the FinanceBench open-source sample (in-corpus filings)
    "What is the FY2018 capital expenditure amount (in USD millions) for 3M?",
    "What are the major products and services that AMD sells as of FY22?",
    "What drove revenue change as of FY22 for AMD?",
    "Is Boeing's business subject to cyclicality?",
]


# --------------------------------------------------------------------------- #
# Cached resources (shared across users) and per-session state
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _shared() -> dict:
    """Process-wide holder: the corpus index is built once and shared by all sessions."""
    return {"lock": threading.Lock()}


def load_base_kb() -> KnowledgeBase:
    holder = _shared()
    if "kb" not in holder:
        with holder["lock"]:
            if "kb" not in holder:
                with st.status("Preparing the knowledge base (first start only)…", expanded=True) as status:
                    holder["kb"] = build_knowledge_base(get_settings(), status=lambda m: status.write(m))
                    status.update(label=f"Knowledge base ready · {len(holder['kb'].chunks):,} passages",
                                  state="complete", expanded=False)
    return holder["kb"]


def init_state() -> None:
    ss = st.session_state
    if "chats" not in ss:
        ss.chats = {}
        ss.current = new_chat()
    ss.setdefault("view", "💬 Chat")
    ss.setdefault("user_api_key", "")
    ss.setdefault("pending_prompt", None)


def new_chat() -> str:
    cid = uuid.uuid4().hex[:8]
    st.session_state.chats[cid] = {"title": "New chat", "messages": [], "created": datetime.now()}
    st.session_state.current = cid
    return cid


def session_kb(base: KnowledgeBase) -> CompositeKnowledgeBase:
    if "session_kb" not in st.session_state:
        st.session_state.session_kb = KnowledgeBase(base.s, base.embedder, base.reranker, fit_embedder=False)
    return CompositeKnowledgeBase(base, st.session_state.session_kb)


def current_settings() -> Settings:
    s = get_settings()
    if st.session_state.get("user_api_key"):
        s = replace(s, llm_api_key=st.session_state.user_api_key)
    if st.session_state.get("user_model"):
        s = replace(s, llm_model=st.session_state.user_model)
    s = replace(s, final_top_k=st.session_state.get("top_k", s.final_top_k))
    return s


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
_CITE = re.compile(r"\[(\d{1,2})\]")


def styled_answer(text: str) -> str:
    """Escape HTML (sources are untrusted) then turn [n] into citation pills."""
    safe = html.escape(text, quote=False)
    return _CITE.sub(lambda m: f'<span class="cite">{m.group(1)}</span>', safe)


def serialise_sources(hits) -> list[dict]:
    out = []
    for i, h in enumerate(hits, start=1):
        c = h.chunk
        out.append({"n": i, "title": c.title, "location": c.location, "source": c.source, "doc_id": c.doc_id,
                    "text": c.text, "relevance": round(h.relevance, 3),
                    "signals": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in h.signals.items()}})
    return out


def render_sources(sources: list[dict], cited: list[int] | None = None) -> None:
    cited = set(cited or [])
    label = f"Sources · {len(sources)}" + (f" · {len(cited)} cited" if cited else "")
    with st.expander(label, expanded=False):
        for s in sources:
            link = s["source"] if str(s["source"]).startswith("http") else ""
            title = html.escape(s["title"])
            title_html = f'<a href="{html.escape(link)}" target="_blank">{title}</a>' if link else title
            mark = " ✓ cited" if s["n"] in cited else ""
            sig = " · ".join(f"{k} {v}" for k, v in s["signals"].items() if v is not None)
            st.markdown(
                f'<div class="src-card"><div class="src-head"><span class="cite">{s["n"]}</span> {title_html}'
                f'<span class="small-muted">{mark}</span></div>'
                f'<div class="src-meta">{html.escape(s["location"])} · relevance {s["relevance"]:.2f}'
                f'{" · " + html.escape(sig) if sig else ""}</div>'
                f'<div class="src-text">{html.escape(s["text"][:1500])}</div></div>', unsafe_allow_html=True)


def render_meta(msg: dict) -> None:
    v = msg.get("verification")
    badges = []
    if msg.get("route") == "smalltalk":
        badges = []
    elif msg.get("route") == "general":
        badges.append('<span class="badge warn">weak document evidence – may use general knowledge</span>')
    elif msg.get("abstained"):
        badges.append('<span class="badge warn">insufficient evidence – abstained</span>')
    if v:
        cls = "ok" if v["faithfulness"] >= 0.8 and not v["invalid"] else "warn"
        badges.append(f'<span class="badge {cls}">supported sentences {v["faithfulness"]:.0%}</span>')
        badges.append(f'<span class="badge">cited {v["coverage"]:.0%}</span>')
        if v["invalid"]:
            badges.append(f'<span class="badge warn">invalid citations {v["invalid"]}</span>')
    badges.append(f'<span class="badge">{msg.get("latency_ms", 0) / 1000:.1f}s</span>')
    badges.append(f'<span class="badge">{html.escape(msg.get("model", ""))}</span>')
    if msg.get("tokens"):
        badges.append(f'<span class="badge">{msg["tokens"]:,} tokens</span>')
    st.markdown(" ".join(badges), unsafe_allow_html=True)
    if v and v.get("unsupported"):
        with st.expander("Sentences the verifier could not match to a cited source"):
            for s in v["unsupported"]:
                st.markdown(f"- {html.escape(s)}")
    if msg.get("trace") and st.session_state.get("show_trace", True):
        with st.expander("Reasoning trace (retrieval → corrective RAG → generation)"):
            for step in msg["trace"]:
                st.markdown(f"**{step['name']}** – {html.escape(step['detail'])} "
                            f"<span class='small-muted'>{step['ms']:.0f} ms</span>", unsafe_allow_html=True)


def render_assistant(msg: dict) -> None:
    st.markdown(styled_answer(msg["content"]), unsafe_allow_html=True)
    render_meta(msg)
    if msg.get("sources") and msg.get("route", "rag") != "smalltalk":
        render_sources(msg["sources"], (msg.get("verification") or {}).get("cited"))


def chat_markdown(chat: dict) -> str:
    lines = [f"# {chat['title']}\n"]
    for m in chat["messages"]:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Copilot'}:** {m['content']}\n")
        for s in m.get("sources", []):
            lines.append(f"  [{s['n']}] {s['title']} – {s['location']} – {s['source']}")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# File ingestion (chat attachments + knowledge-base page)
# --------------------------------------------------------------------------- #
def ingest_files(files, kb: CompositeKnowledgeBase) -> list[str]:
    msgs = []
    for f in files or []:
        name = f.name
        size_mb = f.size / 1e6
        if size_mb > MAX_UPLOAD_MB:
            msgs.append(f"⚠️ {name}: larger than {MAX_UPLOAD_MB} MB, skipped")
            continue
        try:
            pages = parse_bytes(name, f.getvalue(), {"department": "Uploaded", "source_url": f"upload://{name}"})
            n = kb.session.add_pages(pages)
            msgs.append(f"📎 {name}: {len(pages)} pages/sections → {n} passages indexed (private to this session)")
        except Exception as exc:
            msgs.append(f"⚠️ {name}: could not be parsed ({exc})")
    return msgs


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def sidebar(kb: CompositeKnowledgeBase, settings: Settings) -> None:
    ss = st.session_state
    with st.sidebar:
        st.markdown("### ✨ Research Copilot")
        if st.button("✏️  New chat", width="stretch"):
            new_chat()
            ss.view = "💬 Chat"
            st.rerun()

        ss.view = st.radio("Workspace", ["💬 Chat", "📚 Knowledge base", "📊 Evaluation", "🧭 Architecture"],
                           index=["💬 Chat", "📚 Knowledge base", "📊 Evaluation", "🧭 Architecture"].index(ss.view),
                           label_visibility="collapsed")

        st.caption("Chats")
        for cid, chat in sorted(ss.chats.items(), key=lambda kv: kv[1]["created"], reverse=True):
            active = cid == ss.current
            label = ("● " if active else "") + chat["title"][:38]
            if st.button(label, key=f"chat_{cid}", type="secondary" if active else "tertiary",
                         width="stretch"):
                ss.current = cid
                ss.view = "💬 Chat"
                st.rerun()

        st.divider()
        with st.expander("⚙️  Retrieval settings"):
            ss.mode = st.selectbox("Retrieval pipeline", list(MODES), format_func=MODES.get,
                                   index=list(MODES).index(ss.get("mode", "hybrid_rerank")))
            ss.top_k = st.slider("Passages sent to the model", 3, 10, ss.get("top_k", 5))
            ss.corrective = st.toggle("Corrective RAG (rewrite & retry, abstain)", ss.get("corrective", True))
            ss.general_fallback = st.toggle("General-knowledge answer when documents lack evidence",
                                            ss.get("general_fallback", True),
                                            help="Clearly labelled, no citations. Needs an LLM key. "
                                                 "Always off in the evaluation benchmark.")
            ss.show_trace = st.toggle("Show reasoning trace", ss.get("show_trace", True))
            docs = kb.documents()
            ss.doc_filter = st.multiselect("Search only in…", [d["doc_id"] for d in docs],
                                           default=ss.get("doc_filter", []),
                                           format_func=lambda d: next((x["title"] for x in docs if x["doc_id"] == d), d))
        with st.expander("🔑  Language model"):
            st.caption("Any OpenAI-compatible API. Default: Groq free tier. Your key stays in this session only.")
            ss.user_api_key = st.text_input("API key (optional)", value=ss.user_api_key, type="password")
            ss.user_model = st.text_input("Model", value=ss.get("user_model") or settings.llm_model,
                                          help="Groq examples: openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.6-27b")
            if st.button("Test connection", width="stretch"):
                ok, info = LLMClient(settings).test_connection()
                (st.success if ok else st.error)(info)
        llm_label = settings.llm_model if settings.llm_enabled else "⚠️ no API key – extractive mode"
        rr = "on" if (kb.reranker and kb.reranker.available) else "unavailable"
        st.markdown(f"<div class='small-muted'>Embeddings: {html.escape(kb.embedder.name)}<br>"
                    f"Reranker: {rr} · LLM: {html.escape(llm_label)}<br>"
                    f"Passages indexed: {len(kb.chunks):,}</div>", unsafe_allow_html=True)
        chat = ss.chats[ss.current]
        if chat["messages"]:
            st.download_button("⬇️  Export chat (.md)", chat_markdown(chat), file_name=f"chat-{ss.current}.md",
                               width="stretch")


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def view_chat(kb: CompositeKnowledgeBase, settings: Settings) -> None:
    ss = st.session_state
    chat = ss.chats[ss.current]
    orch = RAGOrchestrator(kb, LLMClient(settings), settings)

    submitted = st.chat_input("Ask anything about your documents…", accept_file="multiple",
                              file_type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS])
    prompt, files = None, []
    if submitted:
        prompt = (submitted.text or "").strip()
        files = submitted.files or []
    elif ss.pending_prompt:
        prompt, ss.pending_prompt = ss.pending_prompt, None

    if not chat["messages"] and not prompt and not files:
        st.markdown("<div class='hero'><h1>What can I help you research?</h1>"
                    "<p>Ask about the indexed annual reports and standards, or attach your own files with ＋.</p></div>",
                    unsafe_allow_html=True)
        cols = st.columns(2)
        for i, q in enumerate(SUGGESTIONS):
            if cols[i % 2].button(q, key=f"sugg_{i}", width="stretch"):
                ss.pending_prompt = q
                st.rerun()

    for msg in chat["messages"]:
        with st.chat_message(msg["role"], avatar="✨" if msg["role"] == "assistant" else None):
            if msg["role"] == "assistant":
                render_assistant(msg)
            else:
                st.markdown(html.escape(msg["content"]), unsafe_allow_html=True)

    if files:
        for note in ingest_files(files, kb):
            st.toast(note)
        if not prompt:
            names = ", ".join(f.name for f in files)
            chat["messages"].append({"role": "assistant", "content": f"Indexed {names}. Ask me anything about it.",
                                     "model": "system", "latency_ms": 0})
            st.rerun()

    if not prompt:
        return

    history = [{"role": m["role"], "content": m["content"]} for m in chat["messages"]]
    chat["messages"].append({"role": "user", "content": prompt})
    if chat["title"] == "New chat":
        chat["title"] = prompt[:60]
    with st.chat_message("user"):
        st.markdown(html.escape(prompt), unsafe_allow_html=True)

    with st.chat_message("assistant", avatar="✨"):
        with st.status("Searching the knowledge base…", expanded=False) as status:
            plan = orch.plan(prompt, history, mode=ss.get("mode", "hybrid_rerank"),
                             corrective=ss.get("corrective", True), doc_filter=ss.get("doc_filter") or None,
                             allow_general=ss.get("general_fallback", True))
            for step in plan.trace:
                status.write(f"**{step.name}** – {step.detail}")
            if plan.route == "smalltalk":
                label = "No document search needed"
            elif plan.route == "general":
                label = "Not found in your documents · answering from general knowledge"
            else:
                label = f"Found {len(plan.sources)} passages" + (" · weak evidence" if plan.abstain else "")
            status.update(label=label, state="complete")
        placeholder = st.empty()
        text = ""
        for token in orch.stream_answer(plan, history):
            text += token
            placeholder.markdown(styled_answer(text) + " ▌", unsafe_allow_html=True)
        placeholder.markdown(styled_answer(text), unsafe_allow_html=True)
        result = orch.finalize(plan, text)
        ver = result.verification
        msg = {
            "role": "assistant", "content": text, "sources": serialise_sources(plan.sources),
            "abstained": plan.abstain, "route": plan.route, "latency_ms": result.latency_ms, "model": result.mode_label,
            "tokens": plan.usage.prompt_tokens + plan.usage.completion_tokens,
            "trace": [{"name": t.name, "detail": t.detail, "ms": t.ms} for t in plan.trace],
            "verification": None if ver is None else {
                "faithfulness": ver.faithfulness, "coverage": ver.citation_coverage,
                "invalid": ver.invalid_citations, "cited": ver.cited_sources,
                "unsupported": [s.text for s in ver.claim_sentences if not s.supported]},
        }
        render_meta(msg)
        if msg["sources"] and plan.route != "smalltalk":
            render_sources(msg["sources"], (msg["verification"] or {}).get("cited"))
    chat["messages"].append(msg)


def view_knowledge_base(kb: CompositeKnowledgeBase) -> None:
    st.markdown("## 📚 Knowledge base")
    st.caption("Shared demo corpus (real public filings and standards) plus any files you upload in this session.")
    docs = kb.documents()
    if docs:
        df = pd.DataFrame([{"Title": d["title"], "Type": d["type"], "Pages": d["pages"], "Passages": d["chunks"],
                            "Scope": "your upload" if d.get("uploaded") else "shared corpus",
                            "Source": d["source"]} for d in docs])
        st.dataframe(df, hide_index=True, width="stretch",
                     column_config={"Source": st.column_config.LinkColumn("Source")})
    up = st.file_uploader("Add documents (PDF, DOCX, TXT, MD, HTML, CSV, JSON)", accept_multiple_files=True,
                          type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS])
    if up and st.button("Index uploaded files", type="primary"):
        with st.spinner("Parsing, chunking and embedding…"):
            for note in ingest_files(up, kb):
                st.write(note)
    uploaded = [d for d in docs if d.get("uploaded")]
    if uploaded:
        rm = st.selectbox("Remove an uploaded document", [d["doc_id"] for d in uploaded])
        if st.button("Remove"):
            kb.session.remove_document(rm)
            st.rerun()

    st.markdown("### 🔎 Try the retrievers")
    q = st.text_input("Query", "capital expenditure 2018 3M cash flow")
    cols = st.columns(len(MODES))
    for col, mode in zip(cols, MODES):
        with col:
            st.markdown(f"**{MODES[mode]}**")
            t = time.perf_counter()
            hits = kb.retrieve(q, mode=mode, top_k=5)
            st.caption(f"{(time.perf_counter() - t) * 1000:.0f} ms")
            for h in hits:
                st.markdown(f"<div class='small-muted'>{html.escape(h.chunk.title)} · {html.escape(h.chunk.location)}"
                            f" · rel {h.relevance:.2f}</div>", unsafe_allow_html=True)

    with st.expander("Dataset sources and licences"):
        st.markdown("""
- **FinanceBench** – human-annotated Q&A on U.S. public-company filings, with evidence pages
  ([GitHub](https://github.com/patronus-ai/financebench), [paper](https://arxiv.org/abs/2311.11944)), CC BY-NC 4.0.
  The 10-K PDFs in the demo corpus come from this repository.
- **SEC EDGAR** – original 10-K filings ([EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces)).
- **NIST** – [CSF 2.0](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf),
  [AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) (U.S. Government works).
- **BEIR** – retrieval benchmark ([GitHub](https://github.com/beir-cellar/beir)) for standard IR metrics.
""")


def view_evaluation(kb: CompositeKnowledgeBase, settings: Settings) -> None:
    st.markdown("## 📊 Evaluation")
    path = BENCHMARK_DIR / "evaluation_questions.csv"
    if not path.exists():
        st.info("No benchmark yet. Run `python scripts/build_benchmark.py` locally and commit the CSV.")
        return
    items = load_benchmark(path)
    n_ans = sum(i.answerable for i in items)
    st.caption(f"Benchmark: {len(items)} questions from FinanceBench ({n_ans} answerable from the corpus, "
               f"{len(items) - n_ans} about filings that are not indexed). Relevance = expected document + page.")
    with st.expander("Preview benchmark"):
        st.dataframe(pd.read_csv(path)[["question_id", "question", "expected_answer", "expected_document_id",
                                        "expected_page", "question_type", "answerable"]],
                     hide_index=True, width="stretch")

    modes = st.multiselect("Configurations to compare", list(MODES), default=list(MODES), format_func=MODES.get)
    if st.button("▶ Run retrieval benchmark", type="primary"):
        bar = st.progress(0.0)
        summary, per_q = evaluate_retrieval(kb.base, items, modes, progress=lambda p, t: bar.progress(p, t))
        bar.empty()
        st.session_state.eval_summary, st.session_state.eval_perq = summary, per_q

    if "eval_summary" in st.session_state:
        summary = st.session_state.eval_summary
        main_cols = ["Recall@5", "Precision@5", "MRR", "NDCG@5", "Hit@5", "Recall@10",
                     "P50 latency (ms)", "P95 latency (ms)"]
        st.dataframe(summary[[c for c in main_cols if c in summary.columns]], width="stretch")
        chart = summary[["Recall@5", "MRR", "NDCG@5"]].rename(index=MODES)
        st.bar_chart(chart, stack=False, horizontal=True)
        st.download_button("⬇️ Per-question results (CSV)", st.session_state.eval_perq.to_csv(index=False),
                           file_name="retrieval_per_question.csv")

    st.markdown("### End-to-end answer quality")
    st.caption("Runs the full pipeline (corrective RAG + generation + citation verification). Uses LLM tokens.")
    n = st.slider("Number of questions", 3, len(items), min(10, len(items)))
    if st.button("▶ Run generation benchmark"):
        orch = RAGOrchestrator(kb.base, LLMClient(settings), settings)
        bar = st.progress(0.0)
        summary, df = evaluate_generation(orch, items[:n], st.session_state.get("mode", "hybrid_rerank"),
                                          progress=lambda p, t: bar.progress(p, t))
        bar.empty()
        st.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summary.items()})
        st.dataframe(df, hide_index=True, width="stretch")

    saved = sorted(RESULTS_DIR.glob("*summary*.csv")) if RESULTS_DIR.exists() else []
    if saved:
        with st.expander("Saved results from `scripts/run_evaluation.py`"):
            for f in saved[-3:]:
                st.markdown(f"**{f.name}**")
                st.dataframe(pd.read_csv(f), hide_index=True, width="stretch")


ARCH_DOT = """
digraph G {
  rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#2b2b2b",
  fontcolor="#ececec", color="#555555", fontname="Helvetica", fontsize=11]; edge [color="#8a8a8a", fontcolor="#d0d0d0", fontname="Helvetica", fontsize=10];
  src [label="1. Data sources\\nPDF · DOCX · HTML · MD · CSV · JSON\\nSEC EDGAR · NIST · FinanceBench · uploads"];
  ing [label="2. Ingestion\\nparse · clean · metadata · chunk (fixed / recursive)"];
  vec [label="3A. Vector index\\nbge-small-en-v1.5 (ONNX)"];
  bm  [label="3B. Keyword index\\nBM25"];
  hyb [label="4. Hybrid retrieval\\nReciprocal Rank Fusion → cross-encoder rerank"];
  rel [label="5. Corrective RAG\\nrelevance check", fillcolor="#3b3320"];
  rw  [label="Query rewrite\\n(max 1 retry)", fillcolor="#3b3320"];
  abs [label="Abstain + show\\nclosest sources", fillcolor="#3b2020"];
  llm [label="6. LLM inference\\nOpenAI-compatible API (base or LoRA model)"];
  cit [label="7. Citation & verification\\n[n] validity · term + number support"];
  ui  [label="8. Streamlit chat UI\\nanswers · sources · trace", fillcolor="#1f3b30"];
  ev  [label="Evaluation module\\nRecall/Precision/MRR/NDCG · faithfulness · latency", fillcolor="#20303b"];
  src -> ing -> vec; ing -> bm; vec -> hyb; bm -> hyb; hyb -> rel;
  rel -> llm [label=" good"]; rel -> rw [label=" weak"]; rw -> hyb [style=dashed]; rel -> abs [label=" still weak"];
  llm -> cit -> ui; abs -> ui; hyb -> ev [style=dotted]; cit -> ev [style=dotted];
}
"""


def view_architecture() -> None:
    st.markdown("## 🧭 System architecture")
    st.graphviz_chart(ARCH_DOT, width="stretch")
    st.markdown("""
| Stage | Implementation in this repo |
|---|---|
| Ingestion | `src/ingestion.py` – pypdf, python-docx, BeautifulSoup; page/section metadata |
| Chunking | `src/chunking.py` – fixed vs recursive, chunks never cross pages (precise citations) |
| Indexes | `src/vector_search.py` (cosine, NumPy) · `src/keyword_search.py` (BM25, sparse) |
| Hybrid + rerank | `src/hybrid_retrieval.py` – RRF (k=60) and ms-marco-MiniLM-L-6-v2 cross-encoder |
| Corrective RAG | `src/rag_orchestrator.py` – relevance threshold, query rewrite, abstain |
| Generation | `src/llm.py` – any OpenAI-compatible endpoint; extractive fallback without a key |
| Verification | `src/citation_verifier.py` – citation validity, lexical and numeric support |
| Evaluation | `src/evaluation.py`, `scripts/run_evaluation.py` – FinanceBench and BEIR |

**Known limitations.** Tables in PDFs are extracted as text, so some numbers lose their column headers.
The verifier is a heuristic: a supported sentence is not guaranteed to be correct. Uploaded files live
only in your browser session; the public demo should only receive public documents.
""")


# --------------------------------------------------------------------------- #
def main() -> None:
    init_state()
    base = load_base_kb()
    kb = session_kb(base)
    settings = current_settings()
    sidebar(kb, settings)
    view = st.session_state.view
    if view == "💬 Chat":
        view_chat(kb, settings)
    elif view == "📚 Knowledge base":
        view_knowledge_base(kb)
    elif view == "📊 Evaluation":
        view_evaluation(kb, settings)
    else:
        view_architecture()


main()
