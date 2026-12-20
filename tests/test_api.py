"""API tests for chat, PWA assets, QR generation, and protected /admin endpoints."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app

REAL_KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def _make_test_client(tmp_path: Path) -> TestClient:
    kb_copy = tmp_path / "knowledge_base"
    shutil.copytree(REAL_KB_DIR, kb_copy)
    settings = Settings(
        knowledge_base_dir=kb_copy,
        data_dir=tmp_path / "data",
        chroma_dir=tmp_path / "data" / "chroma_db",
        frontend_dir=FRONTEND_DIR,
        llm_provider="fallback",
        admin_password="test-secret-password",
        session_secret="test-session-secret",
    )
    app = create_app(settings)
    return TestClient(app)


def test_public_endpoints_and_pwa_routes(tmp_path: Path):
    with _make_test_client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["chunk_count"] >= 8

        chat = client.post("/api/chat", json={"message": "What is the price of Karak Chai?"})
        assert chat.status_code == 200
        data = chat.json()
        assert data["grounded"] is True
        assert "4.25" in data["answer"] or "4.85" in data["answer"]
        assert data["citations"]

        qr_png = client.get("/api/qr?url=https://alicafe.example")
        assert qr_png.status_code == 200
        assert qr_png.headers["content-type"] == "image/png"
        assert qr_png.content.startswith(b"\x89PNG")

        qr_svg = client.get("/api/qr?url=https://alicafe.example&fmt=svg")
        assert qr_svg.status_code == 200
        assert "svg" in qr_svg.headers["content-type"]

        for route in ["/", "/qr", "/admin", "/manifest.json", "/sw.js", "/widget.js"]:
            res = client.get(route)
            assert res.status_code == 200, f"Failed route {route}"


def test_admin_auth_upload_reindex_and_delete(tmp_path: Path):
    with _make_test_client(tmp_path) as client:
        assert client.get("/api/admin/files").status_code == 401
        assert (
            client.post("/api/admin/login", json={"password": "wrong"}).status_code
            == 401
        )

        login = client.post(
            "/api/admin/login", json={"password": "test-secret-password"}
        )
        assert login.status_code == 200
        assert login.json()["authenticated"] is True

        files_resp = client.get("/api/admin/files")
        assert files_resp.status_code == 200
        files_before = files_resp.json()
        initial_chunks = files_before["chunk_count"]

        upload = client.post(
            "/api/admin/upload",
            files={
                "file": (
                    "refund_policy.md",
                    b"---\ncategory: policies\nlast_updated: 2026-12-16\nsource_file: refund_policy.md\n---\n\n# Refund Policy\n\n## Refunds\n- Full refund or remake for incorrect orders within 24 hours with receipt.",
                    "text/markdown",
                )
            },
            data={"auto_reindex": "true"},
        )
        assert upload.status_code == 200
        assert upload.json()["index"]["chunk_count"] == initial_chunks + 1

        chat = client.post("/api/chat", json={"message": "What is your refund policy?"})
        assert chat.status_code == 200
        assert "remake" in chat.json()["answer"].lower()

        deleted = client.delete("/api/admin/files/refund_policy.md")
        assert deleted.status_code == 200
        assert deleted.json()["index"]["chunk_count"] == initial_chunks
