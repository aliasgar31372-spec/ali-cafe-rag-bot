"""Integration tests for hybrid retrieval and strict grounding."""

from __future__ import annotations

import asyncio
from pathlib import Path

from backend.config import Settings
from backend.rag.generator import generate_grounded_reply
from backend.rag.retriever import HybridKnowledgeRetriever

REAL_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"


def test_hybrid_search_covers_all_domains(tmp_path: Path):
    retriever = HybridKnowledgeRetriever(
        kb_dir=REAL_KB_DIR,
        chroma_dir=tmp_path / "chroma",
    )
    assert retriever.chunk_count >= 8

    cases = [
        ("Morning Brew Croissant Combo price", "deals_promos.md", "7.50"),
        ("SAMPLE-HALAL-2026-0842", "halal_options_and_cert.md", "2027-01-14"),
        ("SAMPLE-ORG-2026-319", "organic_coffee_cert.md", "Pro-Cert"),
        ("Halal Chicken Shawarma Wrap price", "menu_prices.json", "12.95"),
        ("Friday Jummah hours", "store_timings.json", "1:00 PM - 2:00 PM"),
        ("parking and Wi-Fi", "cafe_faqs.md", "Wi-Fi"),
    ]

    for query, expected_file, expected_snippet in cases:
        hits = retriever.search(query, top_k=3)
        assert hits, f"No hits for {query}"
        joined = "\n".join(h.text for h in hits)
        sources = {h.metadata["source_file"] for h in hits}
        assert expected_file in sources, f"Expected {expected_file} for '{query}', got {sources}"
        assert expected_snippet in joined, f"Expected '{expected_snippet}' in hits for '{query}'"


def test_grounded_reply_and_staff_referral(tmp_path: Path):
    retriever = HybridKnowledgeRetriever(
        kb_dir=REAL_KB_DIR,
        chroma_dir=tmp_path / "chroma",
    )
    settings = Settings(
        knowledge_base_dir=REAL_KB_DIR,
        chroma_dir=tmp_path / "chroma",
        llm_provider="fallback",
    )

    in_scope_hits = retriever.search("What is your Halal certificate number?", top_k=4)
    reply = asyncio.run(
        generate_grounded_reply(
            "What is your Halal certificate number?", in_scope_hits, settings
        )
    )
    assert reply.grounded is True
    assert reply.citations
    assert "SAMPLE-HALAL-2026-0842" in reply.answer

    out_of_scope_hits = retriever.search("Do you accept cryptocurrency or sell gift cards?", top_k=4)
    refusal = asyncio.run(
        generate_grounded_reply(
            "Do you accept cryptocurrency or sell gift cards?", out_of_scope_hits, settings
        )
    )
    assert refusal.grounded is False
    assert refusal.citations == []
    assert "Ali Cafe staff" in refusal.answer
