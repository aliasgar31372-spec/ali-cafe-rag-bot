# Ali Cafe Mobile & PC RAG Customer Assistant

A zero-login, mobile-first Progressive Web App (PWA) and desktop customer assistant for **Ali Cafe**, backed by hybrid RAG search (**ChromaDB + BM25**) over Markdown, JSON, and PDF files in `knowledge_base/`.

## Features
- **Hybrid RAG + Strict Grounding**: Answers only from `knowledge_base/` with source citations (`source_file` + section) and polite staff referrals when details are missing.
- **Mobile & PC PWA**: Responsive from `360px` screens to desktop monitors, installable via `manifest.json` + `sw.js`, with 6 one-tap quick-action chips.
- **Table-Tent QR & Embeddable Widget**: `/qr` generates printable QR cards (`/api/qr`) and a single-line `<script src=".../widget.js"></script>` embed for Ali Cafe's website.
- **Staff Admin (`/admin`)**: Password-protected upload/delete for `.md`, `.json`, and `.pdf` files with one-click re-indexing.

## Models Used
- **Embeddings**: `all-MiniLM-L6-v2` (local ChromaDB ONNX runtime) paired with **BM25** keyword search.
- **Chat LLM** (`LLM_PROVIDER=auto` in `.env`):
  - Uses **Gemini** (`gemini-2.5-flash`) when `GEMINI_API_KEY` is set.
  - Otherwise uses **local Ollama** (`llama3.1:latest` at `http://127.0.0.1:11434`).
  - Falls back to deterministic grounded retrieval snippets if neither model is reachable.

## Quick Start (PC & Phone Live Testing)
1. Activate the virtual environment and start the server:
   ```powershell
   .\.venv\Scripts\uvicorn.exe backend.main:app --host 0.0.0.0 --port 8000
   ```
2. **Test on PC**: Open `http://localhost:8000` (and `/qr`, `/admin`).
3. **Test on your actual phone**:
   - Ensure your phone and PC are on the **same Wi-Fi network**.
   - Find your PC's local IPv4 address (`ipconfig`), e.g. `192.168.1.42`.
   - Allow TCP port `8000` in Windows Defender Firewall (if prompted or via Private network rule).
   - On your PC, open `http://192.168.1.42:8000/qr` and scan the QR code with your phone camera, **or** run a temporary HTTPS tunnel with `cloudflared tunnel --url http://localhost:8000` so iOS/Android can also test PWA installability over HTTPS.

## Running Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
