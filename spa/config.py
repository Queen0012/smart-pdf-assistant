"""Configuration centralisée (variables d'environnement, fichier .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _users(raw: str) -> dict[str, str]:
    """APP_USERS="admin:motdepasse,malyka:autre" -> {"admin": "motdepasse", ...}"""
    users: dict[str, str] = {}
    for pair in raw.split(","):
        if ":" in pair:
            user, pwd = pair.split(":", 1)
            if user.strip() and pwd:
                users[user.strip()] = pwd
    return users


@dataclass(frozen=True)
class Settings:
    app_name: str = "Smart PDF Assistant"
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    num_ctx: int = _int("LLM_NUM_CTX", 8192)
    temperature: float = _float("LLM_TEMPERATURE", 0.2)
    top_k: int = _int("RETRIEVER_TOP_K", 5)
    chunk_size: int = _int("CHUNK_SIZE", 1000)
    chunk_overlap: int = _int("CHUNK_OVERLAP", 150)
    history_turns: int = _int("HISTORY_TURNS", 6)
    whisper_model: str = os.getenv("WHISPER_MODEL", "small")
    data_dir: Path = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data"))).resolve()
    users: dict[str, str] = field(
        default_factory=lambda: _users(os.getenv("APP_USERS", "admin:admin"))
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "chainlit.db"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


settings = Settings()
