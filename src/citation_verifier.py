"""Citation and verification layer.

For every sentence of a generated answer we check:
  1. citation validity  – each [n] marker points to a source that was retrieved;
  2. lexical support    – the cited passage(s) share the sentence's key terms;
  3. numeric support    – every number in the sentence appears in a cited passage
                          (important for financial answers).

This is a transparent heuristic, not a proof of correctness – the UI says so.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .keyword_search import tokenize

_CITE = re.compile(r"\[(\d{1,2})\]")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(*\-])|\n+")
_NUM = re.compile(r"\$?\(?-?\d[\d,]*(?:\.\d+)?%?\)?")


def normalise_number(tok: str) -> str:
    t = tok.strip("$()%").replace(",", "")
    if t.endswith(".00"):
        t = t[:-3]
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return t.lstrip("-")


def numbers_in(text: str) -> set[str]:
    out = set()
    for m in _NUM.findall(text):
        n = normalise_number(m)
        if n and not (len(n) == 4 and n.startswith(("19", "20"))):  # ignore years
            out.add(n)
    return out


@dataclass
class SentenceCheck:
    text: str
    cited: list[int]
    supported: bool
    support_score: float
    missing_numbers: list[str] = field(default_factory=list)


@dataclass
class VerificationReport:
    sentences: list[SentenceCheck]
    cited_sources: list[int]
    invalid_citations: list[int]

    @property
    def claim_sentences(self) -> list[SentenceCheck]:
        return [s for s in self.sentences if len(tokenize(s.text)) >= 3]

    @property
    def faithfulness(self) -> float:
        claims = self.claim_sentences
        return sum(s.supported for s in claims) / len(claims) if claims else 1.0

    @property
    def citation_coverage(self) -> float:
        claims = self.claim_sentences
        return sum(bool(s.cited) for s in claims) / len(claims) if claims else 1.0


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if s and s.strip()]


def verify(answer: str, source_texts: list[str], min_overlap: float = 0.3) -> VerificationReport:
    n_sources = len(source_texts)
    src_tokens = [set(tokenize(t)) for t in source_texts]
    src_numbers = [numbers_in(t) for t in source_texts]
    checks, all_cited, invalid = [], set(), set()

    for sent in split_sentences(answer):
        cited = [int(c) for c in _CITE.findall(sent)]
        valid = [c for c in cited if 1 <= c <= n_sources]
        invalid.update(c for c in cited if c not in valid)
        all_cited.update(valid)
        clean = _CITE.sub("", sent)
        words = set(tokenize(clean))
        nums = numbers_in(clean)
        # if nothing is cited, compare against all sources (gives credit but flags "uncited")
        pool = valid or list(range(1, n_sources + 1))
        best = 0.0
        for c in pool:
            if words:
                best = max(best, len(words & src_tokens[c - 1]) / len(words))
        found_nums = set().union(*(src_numbers[c - 1] for c in pool)) if pool else set()
        missing = sorted(n for n in nums if n not in found_nums)
        supported = bool(valid) and best >= min_overlap and not missing
        if len(words) < 3:  # headings / fillers are not factual claims
            supported = True
        checks.append(SentenceCheck(sent, valid, supported, round(best, 2), missing))

    return VerificationReport(checks, sorted(all_cited), sorted(invalid))
