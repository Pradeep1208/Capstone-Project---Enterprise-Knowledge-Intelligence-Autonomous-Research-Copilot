"""Document ingestion: parse -> clean -> extract metadata.

Every supported file type is normalised into a list of `Page` objects. A
"page" is the smallest unit that carries a citation location: a real PDF page,
a DOCX/Markdown/HTML section, or a block of CSV rows.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import CORPUS_DIR, SUPPORTED_EXTENSIONS


@dataclass
class Page:
    doc_id: str
    title: str
    source: str
    text: str
    page: int | None = None          # 1-indexed page number (PDF) or None
    section: str = ""                # heading / section label
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def location(self) -> str:
        parts = []
        if self.page is not None:
            parts.append(f"p. {self.page}")
        if self.section:
            parts.append(self.section[:80])
        return " · ".join(parts) or "full document"


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
_WS = re.compile(r"[ \t ]+")
_MULTI_NL = re.compile(r"\n{3,}")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


def clean_text(text: str) -> str:
    """Remove common parsing artefacts while keeping paragraph boundaries."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    # PDF tables often put every cell on its own line; drop empty-ish lines
    lines = [ln for ln in lines if ln and ln not in {"$", "%"}]
    text = "\n".join(lines)
    return _MULTI_NL.sub("\n\n", text).strip()


def make_doc_id(name: str) -> str:
    stem = Path(name).stem
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", stem)[:80]


def file_fingerprint(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Parsers – each returns list[(page_number|None, section, text)]
# --------------------------------------------------------------------------- #
def _parse_pdf(data: bytes) -> list[tuple[int | None, str, str]]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    out = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:  # damaged page: skip, keep the rest of the document
            txt = ""
        out.append((i, "", txt))
    return out


def _parse_docx(data: bytes) -> list[tuple[int | None, str, str]]:
    import docx

    document = docx.Document(io.BytesIO(data))
    sections: list[tuple[int | None, str, str]] = []
    heading, buf = "Introduction", []
    for para in document.paragraphs:
        style = (para.style.name or "").lower() if para.style is not None else ""
        if style.startswith("heading") or style == "title":
            if buf:
                sections.append((None, heading, "\n".join(buf)))
            heading, buf = para.text.strip() or heading, []
        elif para.text.strip():
            buf.append(para.text)
    for table in document.tables:  # keep table content searchable
        for row in table.rows:
            buf.append(" | ".join(c.text.strip() for c in row.cells))
    if buf:
        sections.append((None, heading, "\n".join(buf)))
    return sections


_MD_HEADING = re.compile(r"^(#{1,4})\s+(.*)$")


def _parse_markdown(text: str) -> list[tuple[int | None, str, str]]:
    sections, heading, buf = [], "Introduction", []
    for line in text.splitlines():
        m = _MD_HEADING.match(line)
        if m:
            if "".join(buf).strip():
                sections.append((None, heading, "\n".join(buf)))
            heading, buf = m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((None, heading, "\n".join(buf)))
    return sections or [(None, "", text)]


# SEC filings use "Item 1A. Risk Factors" style headings
_SEC_ITEM = re.compile(r"^\s*(item\s+\d{1,2}[a-c]?\.?)\s*(.{0,90})$", re.IGNORECASE)


def _parse_html(data: bytes) -> list[tuple[int | None, str, str]]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(data, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        tag.decompose()
    # Inline XBRL (SEC) hides metadata in <ix:header>; drop it
    for tag in soup.find_all(re.compile(r"^ix:header$", re.I)):
        tag.decompose()
    for tr in soup.find_all("tr"):  # flatten table rows so cells stay together
        cells = [c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
        tr.replace_with(soup.new_string(" | ".join(c for c in cells if c) + "\n"))
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    sections, heading, buf = [], "Document start", []
    for ln in lines:
        is_heading = bool(_SEC_ITEM.match(ln)) and len(ln) < 110
        if is_heading:
            if buf:
                sections.append((None, heading, "\n".join(buf)))
            heading, buf = ln, []
        else:
            buf.append(ln)
    if buf:
        sections.append((None, heading, "\n".join(buf)))
    return sections


def _parse_csv(data: bytes, rows_per_block: int = 40) -> list[tuple[int | None, str, str]]:
    text = data.decode("utf-8", errors="replace")
    reader = list(csv.reader(io.StringIO(text)))
    if not reader:
        return []
    header, rows = reader[0], reader[1:]
    blocks = []
    for start in range(0, len(rows), rows_per_block):
        chunk = rows[start : start + rows_per_block]
        lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, r)) for r in chunk]
        blocks.append((None, f"rows {start + 1}-{start + len(chunk)}", "\n".join(lines)))
    return blocks


def _flatten_json(obj: Any, prefix: str = "") -> list[str]:
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.extend(_flatten_json(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    if isinstance(obj, list):
        out = []
        for i, v in enumerate(obj):
            out.extend(_flatten_json(v, f"{prefix}[{i}]"))
        return out
    return [f"{prefix}: {obj}"]


def _parse_json(data: bytes) -> list[tuple[int | None, str, str]]:
    text = data.decode("utf-8", errors="replace")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:  # JSON Lines
        obj = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    lines = _flatten_json(obj)
    return [(None, f"entries {i + 1}-{min(i + 60, len(lines))}", "\n".join(lines[i : i + 60]))
            for i in range(0, len(lines), 60)]


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_corpus_metadata(corpus_dir: Path = CORPUS_DIR) -> dict[str, dict]:
    meta_file = corpus_dir / "metadata.json"
    if meta_file.exists():
        return json.loads(meta_file.read_text(encoding="utf-8"))
    return {}


def parse_bytes(name: str, data: bytes, extra_meta: dict | None = None) -> list[Page]:
    """Parse raw file bytes into cleaned `Page`s with metadata."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    if ext == ".pdf":
        raw = _parse_pdf(data)
    elif ext == ".docx":
        raw = _parse_docx(data)
    elif ext in (".md", ".markdown"):
        raw = _parse_markdown(data.decode("utf-8", errors="replace"))
    elif ext in (".html", ".htm"):
        raw = _parse_html(data)
    elif ext == ".csv":
        raw = _parse_csv(data)
    elif ext == ".json":
        raw = _parse_json(data)
    else:  # .txt
        raw = [(None, "", data.decode("utf-8", errors="replace"))]

    extra_meta = dict(extra_meta or {})
    doc_id = extra_meta.pop("doc_id", None) or make_doc_id(name)
    title = extra_meta.pop("title", None) or Path(name).stem.replace("_", " ")
    source = extra_meta.pop("source_url", None) or name
    base_meta = {
        "file_name": name,
        "file_type": ext.lstrip("."),
        "fingerprint": file_fingerprint(data),
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **extra_meta,
    }

    pages = []
    for page_no, section, text in raw:
        cleaned = clean_text(text)
        if len(cleaned) < 20:  # skip blank / image-only pages
            continue
        pages.append(Page(doc_id=doc_id, title=title, source=source, text=cleaned,
                          page=page_no, section=section, metadata=dict(base_meta)))
    return pages


def load_directory(corpus_dir: Path = CORPUS_DIR) -> list[Page]:
    """Load every supported file in the corpus folder (with optional metadata.json)."""
    meta = load_corpus_metadata(corpus_dir)
    pages: list[Page] = []
    for path in sorted(corpus_dir.glob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS or path.name == "metadata.json":
            continue
        try:
            pages.extend(parse_bytes(path.name, path.read_bytes(), meta.get(path.name)))
        except Exception as exc:  # malformed files must not crash the app
            print(f"[ingestion] skipped {path.name}: {exc}")
    return pages


def corpus_signature(corpus_dir: Path = CORPUS_DIR) -> str:
    """Cheap fingerprint of the corpus folder, used to invalidate the cached index."""
    h = hashlib.sha1()
    for path in sorted(corpus_dir.glob("*")):
        if path.is_file():
            h.update(path.name.encode())
            h.update(str(path.stat().st_size).encode())
    return h.hexdigest()[:16]
