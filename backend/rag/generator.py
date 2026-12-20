"""Grounded answer generator enforcing strict KB-only responses & citations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import httpx

from backend.config import Settings
from backend.rag.ingest import extract_branch_contact
from backend.rag.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

# Minimum evidence thresholds so unrelated queries trigger staff referral instead of hallucination.
MIN_SEMANTIC_SIMILARITY = 0.25
MIN_BM25_SCORE = 2.00

SYSTEM_PROMPT = """You are the Ali Cafe Customer Assistant.
Answer customer questions strictly and ONLY using the retrieved Knowledge Base Context below.

Rules you MUST follow:
1. Never invent, guess, or extrapolate prices, menu items, ingredients, allergens, discounts, certificate numbers, expiry dates, store hours, or policies not explicitly stated in the context.
2. Quote exact figures (CAD prices, certificate numbers, dates, times) verbatim from the context.
3. Keep replies warm, concise, and easy to read on a mobile screen (use clean bullet points for menus, deals, or hours).
4. Always reference the source (e.g., certificate name, menu section, or document name) naturally in your answer.
5. If the context does not contain enough information to answer the question, do NOT guess—politely tell the customer that detail isn't in your cafe guide and invite them to ask Ali Cafe staff in-store or reach out using the branch contact details if provided in context.
"""


@dataclass
class Citation:
    """Source citation shown to customers beneath an assistant reply."""

    source_file: str
    category: str
    section: str
    last_updated: str

    def to_dict(self) -> dict[str, str]:
        return {
            "source_file": self.source_file,
            "category": self.category,
            "section": self.section,
            "last_updated": self.last_updated,
        }


@dataclass
class AssistantReply:
    """Complete grounded response payload."""

    answer: str
    citations: list[Citation]
    grounded: bool
    provider: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "citations": [c.to_dict() for c in self.citations],
            "grounded": self.grounded,
            "provider": self.provider,
        }


def _dedupe_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
    seen: set[tuple[str, str]] = set()
    out: list[Citation] = []
    for chunk in chunks:
        src = chunk.metadata.get("source_file", "unknown")
        sec = chunk.metadata.get("section", "General")
        key = (src, sec)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Citation(
                source_file=src,
                category=chunk.metadata.get("category", "general"),
                section=sec,
                last_updated=chunk.metadata.get("last_updated", ""),
            )
        )
    return out


def _has_sufficient_evidence(chunks: list[RetrievedChunk]) -> bool:
    if not chunks:
        return False
    best_sem = max(c.semantic_similarity for c in chunks)
    best_bm25 = max(c.bm25_score for c in chunks)
    return best_sem >= MIN_SEMANTIC_SIMILARITY or best_bm25 >= MIN_BM25_SCORE


def _staff_referral_message(settings: Settings) -> str:
    contact = extract_branch_contact(settings.knowledge_base_dir)
    parts = [
        "I don't have that specific detail in Ali Cafe's verified knowledge base, "
        "and I want to make sure you get accurate information."
    ]
    contact_bits: list[str] = []
    if contact.get("phone"):
        contact_bits.append(f"call {contact['phone']}")
    if contact.get("email"):
        contact_bits.append(f"email {contact['email']}")
    if contact_bits:
        parts.append(
            f"Please check with our Ali Cafe staff at the counter, or {' / '.join(contact_bits)}."
        )
    else:
        parts.append("Please ask our Ali Cafe staff at the counter and we'll be happy to help!")
    return " ".join(parts)


def _format_context_block(chunks: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        src = c.metadata.get("source_file", "unknown")
        sec = c.metadata.get("section", "General")
        cat = c.metadata.get("category", "general")
        upd = c.metadata.get("last_updated", "")
        blocks.append(
            f"[Source {i}: {src} | Section: {sec} | Category: {cat} | Updated: {upd}]\n{c.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _extractive_fallback(chunks: list[RetrievedChunk]) -> str:
    """Deterministic grounded answer formatter used when no LLM endpoint is available."""
    top = chunks[:3]
    lines = ["Here is what I found in Ali Cafe's verified records:\n"]
    for chunk in top:
        src = chunk.metadata.get("source_file", "knowledge_base")
        sec = chunk.metadata.get("section", "")
        header = f"**{sec}** (`{src}`)" if sec else f"`{src}`"
        lines.append(f"{header}\n{chunk.text.strip()}\n")
    return "\n".join(lines).strip()


async def _call_ollama(
    settings: Settings,
    query: str,
    context_block: str,
    history: list[dict[str, str]],
) -> str:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history[-4:]:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Knowledge Base Context:\n{context_block}\n\n"
                f"Customer Question: {query}"
            ),
        }
    )

    timeout = httpx.Timeout(connect=3.0, read=120.0, write=10.0, pool=5.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(
            f"{settings.ollama_base_url}/api/chat",
            json={
                "model": settings.ollama_chat_model,
                "messages": messages,
                "stream": False,
                "keep_alive": "15m",
                "options": {"temperature": 0.1, "num_predict": 320},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()


async def _call_gemini(
    settings: Settings,
    query: str,
    context_block: str,
    history: list[dict[str, str]],
) -> str:
    contents: list[dict[str, Any]] = []
    for msg in history[-4:]:
        role = "model" if msg.get("role") == "assistant" else "user"
        content = (msg.get("content") or "").strip()
        if content:
            contents.append({"role": role, "parts": [{"text": content}]})
    contents.append(
        {
            "role": "user",
            "parts": [
                {
                    "text": (
                        f"Knowledge Base Context:\n{context_block}\n\n"
                        f"Customer Question: {query}"
                    )
                }
            ],
        }
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_chat_model}:generateContent"
    )
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            url,
            params={"key": settings.gemini_api_key},
            json={
                "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.1, "maxOutputTokens": 700},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(str(p.get("text", "")) for p in parts).strip()


async def generate_grounded_reply(
    query: str,
    chunks: list[RetrievedChunk],
    settings: Settings,
    history: list[dict[str, str]] | None = None,
) -> AssistantReply:
    """Synthesize a strictly grounded answer from ``chunks`` or refer to staff."""
    if not _has_sufficient_evidence(chunks):
        return AssistantReply(
            answer=_staff_referral_message(settings),
            citations=[],
            grounded=False,
            provider="staff-referral",
        )

    # Filter chunks that actually clear at least a weak relevance floor so citations stay clean.
    relevant = [
        c
        for c in chunks
        if c.semantic_similarity >= 0.18 or c.bm25_score >= 0.8
    ] or chunks[:2]

    citations = _dedupe_citations(relevant[:3])
    context_block = _format_context_block(relevant)
    history = history or []

    provider = settings.llm_provider
    if provider == "auto":
        provider = "gemini" if settings.gemini_api_key else "ollama"

    if provider == "gemini" and settings.gemini_api_key:
        try:
            text = await _call_gemini(settings, query, context_block, history)
            if text:
                return AssistantReply(
                    answer=text,
                    citations=citations,
                    grounded=True,
                    provider=f"gemini:{settings.gemini_chat_model}",
                )
        except Exception as exc:
            logger.warning(
                "Gemini call failed (%s: %s), trying fallback",
                type(exc).__name__,
                exc,
            )

    if provider in ("ollama", "auto"):
        try:
            text = await _call_ollama(settings, query, context_block, history)
            if text:
                return AssistantReply(
                    answer=text,
                    citations=citations,
                    grounded=True,
                    provider=f"ollama:{settings.ollama_chat_model}",
                )
        except Exception as exc:
            logger.warning(
                "Ollama call failed (%s: %s), using extractive fallback",
                type(exc).__name__,
                exc,
            )

    return AssistantReply(
        answer=_extractive_fallback(relevant),
        citations=citations,
        grounded=True,
        provider="retrieval-fallback",
    )
