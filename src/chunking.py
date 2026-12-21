"""Chunking strategies. Chunks never cross a page/section boundary, so every
chunk keeps an exact citation location.

* fixed     – sliding character window with overlap (baseline)
* recursive – split on paragraph > line > sentence > word boundaries, then
              merge pieces up to `chunk_size` with overlap
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .ingestion import Page


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    source: str
    text: str
    page: int | None = None
    section: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def location(self) -> str:
        parts = []
        if self.page is not None:
            parts.append(f"p. {self.page}")
        if self.section:
            parts.append(self.section[:80])
        return " · ".join(parts) or "full document"


def fixed_split(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


_SEPARATORS = ["\n\n", "\n", ". ", "; ", " "]


def _split_recursive(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return fixed_split(text, size, 0)
    sep, rest = seps[0], seps[1:]
    parts = text.split(sep)
    out: list[str] = []
    for i, part in enumerate(parts):
        piece = part + (sep if i < len(parts) - 1 else "")
        if len(piece) > size:
            out.extend(_split_recursive(piece, size, rest))
        elif piece:
            out.append(piece)
    return out


def recursive_split(text: str, size: int, overlap: int) -> list[str]:
    pieces = _split_recursive(text, size, _SEPARATORS)
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if len(current) + len(piece) <= size:
            current += piece
        else:
            if current.strip():
                chunks.append(current.strip())
            tail = current[-overlap:] if overlap else ""
            # start the overlap at a word boundary
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = tail + piece
    if current.strip():
        chunks.append(current.strip())
    return chunks


_WORD = re.compile(r"\w+")


def chunk_pages(pages: list[Page], size: int = 1200, overlap: int = 200,
                strategy: str = "recursive", min_chars: int = 40) -> list[Chunk]:
    splitter = recursive_split if strategy == "recursive" else fixed_split
    chunks: list[Chunk] = []
    for page in pages:
        for j, piece in enumerate(splitter(page.text, size, overlap)):
            if len(piece) < min_chars or len(_WORD.findall(piece)) < 5:
                continue
            loc = page.page if page.page is not None else (page.section[:20] or "x")
            chunks.append(Chunk(
                chunk_id=f"{page.doc_id}::{loc}::{j}",
                doc_id=page.doc_id, title=page.title, source=page.source, text=piece,
                page=page.page, section=page.section,
                metadata={**page.metadata, "chunk_strategy": strategy},
            ))
    # guarantee unique ids (sections can share the first 20 characters)
    seen: dict[str, int] = {}
    for c in chunks:
        if c.chunk_id in seen:
            seen[c.chunk_id] += 1
            c.chunk_id = f"{c.chunk_id}#{seen[c.chunk_id]}"
        else:
            seen[c.chunk_id] = 0
    return chunks
