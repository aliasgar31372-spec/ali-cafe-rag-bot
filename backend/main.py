"""FastAPI entrypoint for the Ali Cafe Mobile & PC RAG Customer Assistant."""

from __future__ import annotations

import io
import json
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import qrcode
import qrcode.image.svg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.auth import (
    SESSION_COOKIE_NAME,
    create_session_token,
    extract_token_from_request,
    require_admin,
    verify_admin_password,
    verify_session_token,
)
from backend.config import Settings, get_settings
from backend.rag.generator import generate_grounded_reply
from backend.rag.ingest import SUPPORTED_EXTENSIONS, list_kb_files
from backend.rag.retriever import HybridKnowledgeRetriever

SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1500)
    history: list[ChatMessage] = Field(default_factory=list)


class AdminLoginRequest(BaseModel):
    password: str = Field(..., min_length=1)


def _sanitize_filename(raw_name: str) -> str:
    base = Path(raw_name).name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    suffix = Path(cleaned).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only .md, .json, and .pdf files are supported.",
        )
    return cleaned


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the Ali Cafe FastAPI application."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        app.state.settings = settings
        app.state.retriever = HybridKnowledgeRetriever(
            kb_dir=settings.knowledge_base_dir,
            chroma_dir=settings.chroma_dir,
        )
        yield

    app = FastAPI(
        title="Ali Cafe RAG Customer Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    def _get_retriever(request: Request) -> HybridKnowledgeRetriever:
        return request.app.state.retriever

    def _get_app_settings(request: Request) -> Settings:
        return getattr(request.app.state, "settings", settings)

    # ------------------------------------------------------------------
    # Public Customer API
    # ------------------------------------------------------------------

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        retriever = _get_retriever(request)
        app_settings = _get_app_settings(request)
        return {
            "status": "ok",
            "chunk_count": retriever.chunk_count,
            "last_indexed_at": retriever.last_indexed_at,
            "llm_model": app_settings.active_llm_label(),
            "embedding_model": "chroma:all-MiniLM-L6-v2 + BM25",
        }

    @app.post("/api/chat")
    async def chat(payload: ChatRequest, request: Request) -> dict[str, Any]:
        retriever = _get_retriever(request)
        app_settings = _get_app_settings(request)
        chunks = retriever.search(payload.message, top_k=5)
        history = [{"role": m.role, "content": m.content} for m in payload.history]
        reply = await generate_grounded_reply(
            query=payload.message,
            chunks=chunks,
            settings=app_settings,
            history=history,
        )
        return reply.to_dict()

    @app.get("/api/qr")
    def generate_qr(
        request: Request,
        url: str | None = Query(default=None, max_length=500),
        fmt: str = Query(default="png", pattern="^(png|svg)$"),
    ) -> Response:
        target_url = (url or str(request.base_url).rstrip("/")).strip()
        if not (target_url.startswith("http://") or target_url.startswith("https://")):
            raise HTTPException(
                status_code=400,
                detail="QR target URL must start with http:// or https://",
            )

        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=2,
        )
        qr.add_data(target_url)
        qr.make(fit=True)

        buf = io.BytesIO()
        if fmt == "svg":
            img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
            img.save(buf)
            return Response(content=buf.getvalue(), media_type="image/svg+xml")

        img = qr.make_image(fill_color="#2C1A12", back_color="#FFFBF5")
        img.save(buf, format="PNG")
        return Response(
            content=buf.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    # ------------------------------------------------------------------
    # Password-Protected Admin API
    # ------------------------------------------------------------------

    @app.get("/api/admin/status")
    def admin_status(request: Request) -> dict[str, bool]:
        app_settings = _get_app_settings(request)
        token = extract_token_from_request(request)
        return {
            "authenticated": bool(
                token and verify_session_token(token, app_settings)
            )
        }

    @app.post("/api/admin/login")
    def admin_login(
        payload: AdminLoginRequest, request: Request
    ) -> JSONResponse:
        app_settings = _get_app_settings(request)
        if not verify_admin_password(payload.password, app_settings):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect admin password.",
            )
        token = create_session_token(app_settings)
        resp = JSONResponse({"authenticated": True, "token": token})
        resp.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            max_age=43200,
        )
        return resp

    @app.post("/api/admin/logout")
    def admin_logout() -> JSONResponse:
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(SESSION_COOKIE_NAME)
        return resp

    @app.get("/api/admin/files", dependencies=[Depends(require_admin)])
    def admin_list_files(request: Request) -> dict[str, Any]:
        app_settings = _get_app_settings(request)
        retriever = _get_retriever(request)
        return {
            "files": list_kb_files(app_settings.knowledge_base_dir),
            "chunk_count": retriever.chunk_count,
            "last_indexed_at": retriever.last_indexed_at,
        }

    @app.post("/api/admin/upload", dependencies=[Depends(require_admin)])
    async def admin_upload(
        request: Request,
        file: UploadFile = File(...),
        category: str = Form(default=""),
        auto_reindex: bool = Form(default=True),
    ) -> dict[str, Any]:
        app_settings = _get_app_settings(request)
        retriever = _get_retriever(request)

        safe_name = _sanitize_filename(file.filename or "")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="File exceeds 10 MB limit.")

        if safe_name.endswith(".json"):
            try:
                json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid JSON file: {exc}"
                ) from exc

        app_settings.knowledge_base_dir.mkdir(parents=True, exist_ok=True)
        target = (app_settings.knowledge_base_dir / safe_name).resolve()
        if target.parent != app_settings.knowledge_base_dir.resolve():
            raise HTTPException(status_code=400, detail="Invalid file path.")

        target.write_bytes(content)

        # Save optional metadata sidecar for PDFs so category & update date persist.
        if safe_name.endswith(".pdf") and category.strip():
            sidecar = target.with_suffix(".pdf.meta.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "category": category.strip(),
                        "last_updated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                        "source_file": safe_name,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        reindex_info = retriever.reindex() if auto_reindex else None
        return {
            "uploaded": safe_name,
            "size_bytes": len(content),
            "reindexed": auto_reindex,
            "index": reindex_info,
        }

    @app.delete(
        "/api/admin/files/{filename}", dependencies=[Depends(require_admin)]
    )
    def admin_delete_file(filename: str, request: Request) -> dict[str, Any]:
        app_settings = _get_app_settings(request)
        retriever = _get_retriever(request)
        safe_name = _sanitize_filename(filename)
        target = (app_settings.knowledge_base_dir / safe_name).resolve()
        if target.parent != app_settings.knowledge_base_dir.resolve() or not target.exists():
            raise HTTPException(status_code=404, detail="File not found.")
        target.unlink()
        sidecar = target.with_suffix(target.suffix + ".meta.json")
        if sidecar.exists():
            sidecar.unlink()
        reindex_info = retriever.reindex()
        return {"deleted": safe_name, "index": reindex_info}

    @app.post("/api/admin/reindex", dependencies=[Depends(require_admin)])
    def admin_reindex(request: Request) -> dict[str, Any]:
        retriever = _get_retriever(request)
        return retriever.reindex()

    # ------------------------------------------------------------------
    # Frontend PWA, QR, Widget & Admin Routes
    # ------------------------------------------------------------------

    fe_dir = settings.frontend_dir

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(fe_dir / "index.html")

    @app.get("/admin", include_in_schema=False)
    def serve_admin() -> FileResponse:
        return FileResponse(fe_dir / "admin.html")

    @app.get("/qr", include_in_schema=False)
    def serve_qr_page() -> FileResponse:
        return FileResponse(fe_dir / "qr.html")

    @app.get("/manifest.json", include_in_schema=False)
    def serve_manifest() -> FileResponse:
        return FileResponse(
            fe_dir / "manifest.json", media_type="application/manifest+json"
        )

    @app.get("/sw.js", include_in_schema=False)
    def serve_sw() -> FileResponse:
        return FileResponse(
            fe_dir / "sw.js",
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/"},
        )

    @app.get("/widget.js", include_in_schema=False)
    def serve_widget() -> FileResponse:
        return FileResponse(
            fe_dir / "widget.js", media_type="application/javascript"
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> FileResponse:
        return FileResponse(fe_dir / "icons" / "icon-192.png", media_type="image/png")

    if (fe_dir / "css").exists():
        app.mount("/css", StaticFiles(directory=str(fe_dir / "css")), name="css")
    if (fe_dir / "js").exists():
        app.mount("/js", StaticFiles(directory=str(fe_dir / "js")), name="js")
    if (fe_dir / "icons").exists():
        app.mount("/icons", StaticFiles(directory=str(fe_dir / "icons")), name="icons")

    return app


app = create_app()
