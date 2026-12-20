"""Application configuration loaded from environment and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class Settings:
    """Central runtime configuration for Ali Cafe Assistant."""

    base_dir: Path = BASE_DIR
    knowledge_base_dir: Path = Path(
        os.getenv("KNOWLEDGE_BASE_DIR", str(BASE_DIR / "knowledge_base"))
    )
    data_dir: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))
    chroma_dir: Path = Path(
        os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma_db"))
    )
    frontend_dir: Path = Path(
        os.getenv("FRONTEND_DIR", str(BASE_DIR / "frontend"))
    )

    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    ollama_base_url: str = os.getenv(
        "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
    ).rstrip("/")
    ollama_chat_model: str = os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:latest")

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash")

    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "chroma").strip().lower()

    admin_password: str = os.getenv("ADMIN_PASSWORD", "alicafe-admin")
    session_secret: str = os.getenv(
        "SESSION_SECRET", "ali-cafe-local-dev-secret-2026"
    )

    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))

    def active_llm_label(self) -> str:
        """Return a human-readable identifier of the configured chat model."""
        if self.llm_provider == "gemini" or (
            self.llm_provider == "auto" and self.gemini_api_key
        ):
            return f"gemini:{self.gemini_chat_model}"
        if self.llm_provider == "fallback":
            return "retrieval-fallback"
        return f"ollama:{self.ollama_chat_model}"


def get_settings() -> Settings:
    """Build fresh settings from the current environment."""
    return Settings(
        knowledge_base_dir=Path(
            os.getenv("KNOWLEDGE_BASE_DIR", str(BASE_DIR / "knowledge_base"))
        ),
        data_dir=Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))),
        chroma_dir=Path(
            os.getenv("CHROMA_DIR", str(BASE_DIR / "data" / "chroma_db"))
        ),
        frontend_dir=Path(
            os.getenv("FRONTEND_DIR", str(BASE_DIR / "frontend"))
        ),
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        ollama_base_url=os.getenv(
            "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
        ).rstrip("/"),
        ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:latest"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_chat_model=os.getenv("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "chroma").strip().lower(),
        admin_password=os.getenv("ADMIN_PASSWORD", "alicafe-admin"),
        session_secret=os.getenv(
            "SESSION_SECRET", "ali-cafe-local-dev-secret-2026"
        ),
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
    )
