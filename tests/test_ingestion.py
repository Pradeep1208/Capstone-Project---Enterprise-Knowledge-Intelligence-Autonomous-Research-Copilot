import io
import json

import docx

from src.chunking import chunk_pages, fixed_split, recursive_split
from src.ingestion import clean_text, parse_bytes


def test_clean_text_removes_artifacts():
    assert clean_text("Reve-\nnue   grew\n\n\n\n$\nstrongly") == "Revenue grew\nstrongly"


def test_markdown_sections():
    md = b"# Intro\nHello world text here.\n## Install\nRun pip install now please."
    pages = parse_bytes("guide.md", md)
    assert [p.section for p in pages] == ["Intro", "Install"]
    assert pages[0].metadata["file_type"] == "md"


def test_csv_and_json():
    csv_pages = parse_bytes("t.csv", b"name,revenue\nA,10\nB,20\n" + b"C,30\n" * 5)
    assert "revenue: 10" in csv_pages[0].text
    js = parse_bytes("t.json", json.dumps({"company": {"name": "Acme", "segments": ["A", "B"]}}).encode())
    assert "company.name: Acme" in js[0].text


def test_html_sec_items():
    html = b"<html><body><p>Item 1A. Risk Factors</p><p>Supply chain risk is described here in detail.</p>" \
           b"<p>Item 7. Management's Discussion</p><p>Revenue increased due to data center demand.</p></body></html>"
    pages = parse_bytes("f.html", html)
    assert pages[0].section.startswith("Item 1A")
    assert "data center" in pages[-1].text


def test_docx_headings():
    d = docx.Document()
    d.add_heading("Policy", level=1)
    d.add_paragraph("Employees must use multi-factor authentication for remote access.")
    buf = io.BytesIO()
    d.save(buf)
    pages = parse_bytes("p.docx", buf.getvalue())
    assert pages[0].section == "Policy" and "multi-factor" in pages[0].text


def test_chunking_respects_size_and_pages():
    text = ("Sentence number %d is here. " * 200) % tuple(range(200))
    for splitter in (fixed_split, recursive_split):
        parts = splitter(text, 300, 50)
        assert all(len(p) <= 300 for p in parts) and len(parts) > 5
    pages = parse_bytes("a.txt", text.encode())
    chunks = chunk_pages(pages, 400, 50)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
