from src.citation_verifier import numbers_in, verify
from src.config import Settings
from src.embeddings import Embedder
from src.hybrid_retrieval import KnowledgeBase
from src.ingestion import Page
from src.llm import LLMClient
from src.rag_orchestrator import RAGOrchestrator

SOURCES = ["Purchases of property, plant and equipment (PP&E) (1,577) in 2018 for 3M.",
           "Net sales increased 3% to 32,765 million."]


def test_numbers_normalised():
    assert {"1577", "32765"} <= numbers_in("$1,577.00 and 32,765")


def test_supported_and_invalid_citations():
    rep = verify("3M capital expenditure was $1,577 million in 2018 [1]. Sales grew to 99,999 million [2]. "
                 "Something else entirely here [7].", SOURCES)
    s1, s2, s3 = rep.sentences
    assert s1.supported and s1.cited == [1]
    assert not s2.supported and "99999" in s2.missing_numbers
    assert 7 in rep.invalid_citations
    assert 0 < rep.faithfulness < 1


def test_extractive_mode_and_abstain():
    s = Settings(llm_api_key="")
    kb = KnowledgeBase(s, Embedder("lsa", backend="lsa"), None)
    kb.add_pages([Page(doc_id=f"d{i}", title="3M 2018 10K", source="t", text=t * 3, page=i + 1)
                  for i, t in enumerate(SOURCES)])
    orch = RAGOrchestrator(kb, LLMClient(s), s)
    res = orch.answer("What were purchases of property plant and equipment for 3M?", mode="hybrid")
    assert not res.plan.abstain and "[1]" in res.answer
    weak = orch.answer("Who won the football world cup?", mode="hybrid")
    assert weak.plan.abstain and weak.verification is None
    assert any(t.name.startswith("Corrective retry") for t in weak.plan.trace)


def test_smalltalk_and_general_routing():
    from src.rag_orchestrator import is_smalltalk

    assert is_smalltalk("hello") and is_smalltalk("Hi there!") and is_smalltalk("thanks a lot")
    assert not is_smalltalk("Sundar Pichai") and not is_smalltalk("What was 3M revenue in 2018?")
    s = Settings(llm_api_key="")
    kb = KnowledgeBase(s, Embedder("lsa", backend="lsa"), None)
    kb.add_pages([Page(doc_id="d", title="3M 2018 10K", source="t", text=SOURCES[0] * 3, page=1)])
    orch = RAGOrchestrator(kb, LLMClient(s), s)
    hi = orch.answer("hello")
    assert hi.plan.route == "smalltalk" and not hi.plan.sources and "3M 2018 10K" in hi.answer
    # without an LLM the general fallback is impossible -> abstain
    plan = orch.plan("Who won the football world cup?", mode="hybrid", allow_general=True)
    assert plan.route == "rag" and plan.abstain
