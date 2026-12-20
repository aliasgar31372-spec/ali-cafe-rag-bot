"""Format-aware document chunking with normalized metadata for Ali Cafe KB."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".md", ".json", ".pdf"}


@dataclass
class DocumentChunk:
    """Single searchable chunk with normalized source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str]


def _file_mtime_iso(path: Path) -> str:
    ts = path.stat().st_mtime
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _infer_category(filename: str) -> str:
    lower = filename.lower()
    if "deal" in lower or "promo" in lower:
        return "deals_and_promotions"
    if "halal" in lower:
        return "halal_options_and_certification"
    if "organic" in lower or "coffee" in lower:
        return "organic_coffee_certification"
    if "menu" in lower or "price" in lower:
        return "menu_and_prices"
    if "timing" in lower or "hour" in lower or "store" in lower:
        return "store_timings"
    if "faq" in lower:
        return "customer_faqs"
    return Path(filename).stem.lower().replace(" ", "_")


def _load_sidecar_metadata(path: Path) -> dict[str, str]:
    sidecar = path.with_suffix(path.suffix + ".meta.json")
    if sidecar.exists():
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _split_markdown_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.DOTALL)
    if not match:
        return {}, raw
    try:
        parsed = yaml.safe_load(match.group(1)) or {}
        if not isinstance(parsed, dict):
            parsed = {}
    except yaml.YAMLError:
        parsed = {}
    meta = {str(k): str(v) for k, v in parsed.items() if v is not None}
    return meta, match.group(2)


def _chunk_markdown(path: Path) -> list[DocumentChunk]:
    raw = path.read_text(encoding="utf-8")
    fm, body = _split_markdown_frontmatter(raw)
    category = fm.get("category") or _infer_category(path.name)
    last_updated = fm.get("last_updated") or _file_mtime_iso(path)
    source_file = fm.get("source_file") or path.name

    # Extract top-level H1 heading for context prefixing.
    h1_match = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
    doc_title = h1_match.group(1).strip() if h1_match else path.stem

    # Split into ## sections while preserving preamble when present.
    parts = re.split(r"(?=^##\s+)", body.strip(), flags=re.MULTILINE)
    chunks: list[DocumentChunk] = []
    idx = 0

    for part in parts:
        section_text = part.strip()
        if not section_text:
            continue
        # Skip standalone top-level "# Title" preamble with no body lines.
        non_empty_lines = [ln for ln in section_text.splitlines() if ln.strip()]
        if len(non_empty_lines) == 1 and non_empty_lines[0].startswith("# "):
            continue

        heading_match = re.match(r"^##\s+(.+)$", section_text, flags=re.MULTILINE)
        section_name = heading_match.group(1).strip() if heading_match else doc_title

        # If a section contains FAQ Q&A pairs, group 2 Q&As per chunk for sharp retrieval.
        qa_blocks = re.split(r"(?=^\*\*Q:)", section_text, flags=re.MULTILINE)
        if len(qa_blocks) > 2:
            qa_items = [b.strip() for b in qa_blocks if b.strip() and b.strip().startswith("**Q:")]
            for i in range(0, len(qa_items), 2):
                group = "\n\n".join(qa_items[i : i + 2])
                first_q = qa_items[i].splitlines()[0].replace("**Q:", "").replace("**", "").strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_file}::chunk-{idx}",
                        text=f"{doc_title}\n\n{group}",
                        metadata={
                            "category": category,
                            "last_updated": last_updated,
                            "source_file": source_file,
                            "section": first_q[:80],
                            "file_type": "markdown",
                        },
                    )
                )
                idx += 1
            continue

        # Standard section chunk (split further only if very large).
        if len(section_text) <= 1400:
            prefixed = (
                section_text
                if section_text.startswith("# ")
                else f"{doc_title} — {section_text}"
            )
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_file}::chunk-{idx}",
                    text=prefixed,
                    metadata={
                        "category": category,
                        "last_updated": last_updated,
                        "source_file": source_file,
                        "section": section_name,
                        "file_type": "markdown",
                    },
                )
            )
            idx += 1
        else:
            for sub in _split_overlapping_text(section_text, max_chars=1100, overlap=150):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{source_file}::chunk-{idx}",
                        text=f"{doc_title} — {section_name}\n\n{sub}",
                        metadata={
                            "category": category,
                            "last_updated": last_updated,
                            "source_file": source_file,
                            "section": section_name,
                            "file_type": "markdown",
                        },
                    )
                )
                idx += 1

    return chunks


def _format_menu_item(item: dict[str, Any], currency: str) -> str:
    lines = [f"- {item.get('name', 'Unnamed Item')}"]
    if isinstance(item.get("sizes"), dict):
        size_parts = [f"{size}: ${price:.2f} {currency}" for size, price in item["sizes"].items()]
        lines.append(f"  Prices: {', '.join(size_parts)}")
    elif "price" in item:
        lines.append(f"  Price: ${float(item['price']):.2f} {currency}")
    if item.get("description"):
        lines.append(f"  Description: {item['description']}")

    flags: list[str] = []
    if item.get("halal_certified"):
        flags.append("Halal Certified")
    if item.get("organic_coffee"):
        flags.append("Certified Organic Coffee")
    if item.get("vegan"):
        flags.append("Vegan")
    if flags:
        lines.append(f"  Dietary: {', '.join(flags)}")

    allergens = item.get("allergens") or []
    lines.append(
        f"  Allergens: {', '.join(allergens) if allergens else 'None listed'}"
    )
    return "\n".join(lines)


def _chunk_json(path: Path) -> list[DocumentChunk]:
    data = json.loads(path.read_text(encoding="utf-8"))
    meta_block = data.get("metadata", {}) if isinstance(data, dict) else {}
    category = str(meta_block.get("category") or _infer_category(path.name))
    last_updated = str(meta_block.get("last_updated") or _file_mtime_iso(path))
    source_file = str(meta_block.get("source_file") or path.name)
    currency = str(meta_block.get("currency") or "CAD")

    chunks: list[DocumentChunk] = []
    idx = 0

    # Menu JSON structure
    if isinstance(data, dict) and isinstance(data.get("categories"), list):
        overview_lines = [f"Ali Cafe Full Menu & Prices (Currency: {currency}):"]
        for cat in data["categories"]:
            cat_name = str(cat.get("name", "Menu"))
            items = cat.get("items", [])
            cat_lines = [f"Ali Cafe Menu — {cat_name} (Currency: {currency}):"]
            item_summaries: list[str] = []
            for item in items:
                formatted = _format_menu_item(item, currency)
                cat_lines.append(formatted)
                if isinstance(item.get("sizes"), dict):
                    prices = "/".join(f"${p:.2f}" for p in item["sizes"].values())
                    item_summaries.append(f"{item['name']} ({prices})")
                elif "price" in item:
                    item_summaries.append(f"{item['name']} (${float(item['price']):.2f})")
            overview_lines.append(f"- {cat_name}: {', '.join(item_summaries)}")

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_file}::chunk-{idx}",
                    text="\n".join(cat_lines),
                    metadata={
                        "category": category,
                        "last_updated": last_updated,
                        "source_file": source_file,
                        "section": cat_name,
                        "file_type": "json",
                    },
                )
            )
            idx += 1

        # Add full menu overview chunk at the top so "Full Menu & Prices" returns all categories.
        chunks.insert(
            0,
            DocumentChunk(
                chunk_id=f"{source_file}::overview",
                text="\n".join(overview_lines),
                metadata={
                    "category": category,
                    "last_updated": last_updated,
                    "source_file": source_file,
                    "section": "Full Menu Overview",
                    "file_type": "json",
                },
            ),
        )
        return chunks

    # Store timings JSON structure
    if isinstance(data, dict) and isinstance(data.get("branch"), dict):
        branch = data["branch"]
        hours = branch.get("hours", {})
        hours_lines = [f"  - {day}: {time_str}" for day, time_str in hours.items()]
        text = "\n".join(
            [
                f"Branch: {branch.get('name', 'Ali Cafe')}",
                f"Address: {branch.get('address', 'N/A')}",
                f"Phone: {branch.get('phone', 'N/A')}",
                f"Email: {branch.get('email', 'N/A')}",
                "Opening Hours:",
                *hours_lines,
                f"Holiday Notes: {branch.get('holiday_notes', 'N/A')}",
            ]
        )
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_file}::branch",
                text=text,
                metadata={
                    "category": category,
                    "last_updated": last_updated,
                    "source_file": source_file,
                    "section": "Store Hours & Branch Contact",
                    "file_type": "json",
                },
            )
        )
        return chunks

    # Generic JSON fallback for staff-uploaded JSON files
    pretty = json.dumps(data, indent=2, ensure_ascii=False)
    for part in _split_overlapping_text(pretty, max_chars=1200, overlap=150):
        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_file}::chunk-{idx}",
                text=f"Source: {source_file}\n{part}",
                metadata={
                    "category": category,
                    "last_updated": last_updated,
                    "source_file": source_file,
                    "section": "JSON Data",
                    "file_type": "json",
                },
            )
        )
        idx += 1
    return chunks


def _chunk_pdf(path: Path) -> list[DocumentChunk]:
    sidecar = _load_sidecar_metadata(path)
    category = sidecar.get("category") or _infer_category(path.name)
    last_updated = sidecar.get("last_updated") or _file_mtime_iso(path)
    source_file = sidecar.get("source_file") or path.name

    reader = PdfReader(str(path))
    chunks: list[DocumentChunk] = []
    idx = 0

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for sub in _split_overlapping_text(text, max_chars=1200, overlap=180):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{source_file}::p{page_num}-{idx}",
                    text=f"[{source_file} - Page {page_num}]\n{sub}",
                    metadata={
                        "category": category,
                        "last_updated": last_updated,
                        "source_file": source_file,
                        "section": f"Page {page_num}",
                        "file_type": "pdf",
                    },
                )
            )
            idx += 1
    return chunks


def _split_overlapping_text(
    text: str, max_chars: int = 1100, overlap: int = 150
) -> list[str]:
    clean = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []

    results: list[str] = []
    start = 0
    while start < len(clean):
        end = min(start + max_chars, len(clean))
        if end < len(clean):
            split_at = clean.rfind("\n", start, end)
            if split_at <= start + max_chars // 3:
                split_at = clean.rfind(" ", start, end)
            if split_at > start + max_chars // 3:
                end = split_at
        piece = clean[start:end].strip()
        if piece:
            results.append(piece)
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return results


def load_all_documents(kb_dir: Path) -> list[DocumentChunk]:
    """Parse all supported Markdown, JSON, and PDF files in ``kb_dir``."""
    if not kb_dir.exists():
        return []

    chunks: list[DocumentChunk] = []
    for path in sorted(kb_dir.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            continue
        if suffix == ".md":
            chunks.extend(_chunk_markdown(path))
        elif suffix == ".json":
            chunks.extend(_chunk_json(path))
        elif suffix == ".pdf":
            chunks.extend(_chunk_pdf(path))
    return chunks


def list_kb_files(kb_dir: Path) -> list[dict[str, Any]]:
    """Return metadata summary for all supported files in ``kb_dir``."""
    if not kb_dir.exists():
        return []
    entries: list[dict[str, Any]] = []
    for path in sorted(kb_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        category = _infer_category(path.name)
        last_updated = _file_mtime_iso(path)
        if path.suffix.lower() == ".md":
            fm, _ = _split_markdown_frontmatter(path.read_text(encoding="utf-8"))
            category = fm.get("category") or category
            last_updated = fm.get("last_updated") or last_updated
        elif path.suffix.lower() == ".json":
            try:
                meta = json.loads(path.read_text(encoding="utf-8")).get("metadata", {})
                category = str(meta.get("category") or category)
                last_updated = str(meta.get("last_updated") or last_updated)
            except (OSError, json.JSONDecodeError):
                pass
        elif path.suffix.lower() == ".pdf":
            sidecar = _load_sidecar_metadata(path)
            category = sidecar.get("category") or category
            last_updated = sidecar.get("last_updated") or last_updated

        entries.append(
            {
                "filename": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "category": category,
                "last_updated": last_updated,
            }
        )
    return entries


def extract_branch_contact(kb_dir: Path) -> dict[str, str]:
    """Extract branch phone/email/name from store_timings.json for staff referrals."""
    timings_path = kb_dir / "store_timings.json"
    if not timings_path.exists():
        return {}
    try:
        data = json.loads(timings_path.read_text(encoding="utf-8"))
        branch = data.get("branch", {})
        return {
            "name": str(branch.get("name", "Ali Cafe")),
            "phone": str(branch.get("phone", "")),
            "email": str(branch.get("email", "")),
        }
    except (OSError, json.JSONDecodeError):
        return {}
