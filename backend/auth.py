"""Stateless HMAC session authentication for the Ali Cafe /admin endpoints."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time

from fastapi import HTTPException, Request, status

from backend.config import Settings, get_settings

SESSION_COOKIE_NAME = "alicafe_admin_session"


def verify_admin_password(password: str, settings: Settings) -> bool:
    """Constant-time comparison against configured admin password."""
    return hmac.compare_digest(
        password.encode("utf-8"),
        settings.admin_password.encode("utf-8"),
    )


def create_session_token(settings: Settings, ttl_seconds: int = 43200) -> str:
    """Create an HMAC-signed session token valid for ``ttl_seconds``."""
    payload = {
        "exp": int(time.time()) + ttl_seconds,
        "nonce": secrets.token_hex(8),
    }
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    encoded = base64.urlsafe_b64encode(raw).decode("ascii")
    sig = hmac.new(
        settings.session_secret.encode("utf-8"),
        encoded.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    return f"{encoded}.{sig}"


def verify_session_token(token: str, settings: Settings) -> bool:
    """Validate token signature and expiration timestamp."""
    if not token or "." not in token:
        return False
    encoded, sig = token.split(".", 1)
    expected_sig = hmac.new(
        settings.session_secret.encode("utf-8"),
        encoded.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return False
    try:
        padded = encoded + "=" * (-len(encoded) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
        return int(payload.get("exp", 0)) > int(time.time())
    except (ValueError, KeyError, TypeError):
        return False


def extract_token_from_request(request: Request) -> str | None:
    """Read session token from cookie or Authorization Bearer header."""
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        return cookie_token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def require_admin(request: Request) -> None:
    """FastAPI dependency enforcing valid admin session authentication."""
    settings: Settings = getattr(request.app.state, "settings", None) or get_settings()
    token = extract_token_from_request(request)
    if not token or not verify_session_token(token, settings):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required.",
        )
