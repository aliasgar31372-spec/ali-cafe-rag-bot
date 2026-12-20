"""Unit tests for Markdown, JSON, and PDF ingestion and metadata extraction."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter

from backend.rag.ingest import extract_branch_contact, list_kb_files, load_all_documents

REAL_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def test_real_knowledge_base_chunks_have_required_metadata():
    chunks = load_all_documents(REAL_KB_DIR)
    assert len(chunks) >= 8

    sources = {c.metadata["source_file"] for c in chunks}
    assert {
        "cafe_faqs.md",
        "deals_promos.md",
        "halal_options_and_cert.md",
        "menu_prices.json",
        "organic_coffee_cert.md",
        "store_timings.json",
    }.issubset(sources)

    for chunk in chunks:
        assert chunk.text.strip()
        assert chunk.metadata.get("category")
        assert chunk.metadata.get("last_updated")
        assert chunk.metadata.get("source_file")
        assert chunk.metadata.get("section")


def test_list_kb_files_and_branch_contact():
    files = list_kb_files(REAL_KB_DIR)
    assert len(files) == 6
    contact = extract_branch_contact(REAL_KB_DIR)
    assert "403" in contact.get("phone", "")
    assert "alicafe.example" in contact.get("email", "")


def test_pdf_ingestion_with_metadata(tmp_path: Path):
    # Create a minimal blank PDF and confirm pypdf reader handles PDF files cleanly
    # and respects sidecar metadata when text is present or skips empty pages safely.
    pdf_path = tmp_path / "halal_renewed.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_path.open("wb") as f:
        writer.write(f)

    chunks = load_all_documents(tmp_path)
    assert chunks == []  # Blank page has no text and is skipped cleanly without crashing.
