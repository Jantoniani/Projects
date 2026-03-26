from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    serpapi_api_key: str
    openai_api_key: str
    openai_model: str
    default_query: str
    default_max_results: int
    ai_digest_to_email: str | None
    smtp_host: str | None
    smtp_port: int
    smtp_use_tls: bool
    smtp_use_ssl: bool
    smtp_username: str | None
    smtp_password: str | None
    smtp_from_email: str | None

    @classmethod
    def from_env(cls, dotenv_path: str | None = None) -> "Settings":
        env_path = Path(dotenv_path) if dotenv_path else _project_root() / ".env"
        load_dotenv(env_path, override=False)

        serpapi_api_key = os.getenv("SERPAPI_API_KEY", "").strip()
        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if not serpapi_api_key:
            raise ValueError("Missing required environment variable: SERPAPI_API_KEY")
        if not openai_api_key:
            raise ValueError("Missing required environment variable: OPENAI_API_KEY")

        return cls(
            serpapi_api_key=serpapi_api_key,
            openai_api_key=openai_api_key,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip(),
            default_query=os.getenv(
                "DEFAULT_QUERY",
                "latest advancements in artificial intelligence",
            ).strip(),
            default_max_results=int(os.getenv("DEFAULT_MAX_RESULTS", "6")),
            ai_digest_to_email=os.getenv("AI_DIGEST_TO_EMAIL", "").strip() or None,
            smtp_host=os.getenv("SMTP_HOST", "").strip() or None,
            smtp_port=int(os.getenv("SMTP_PORT", "587")),
            smtp_use_tls=_as_bool(os.getenv("SMTP_USE_TLS"), default=True),
            smtp_use_ssl=_as_bool(os.getenv("SMTP_USE_SSL"), default=False),
            smtp_username=os.getenv("SMTP_USERNAME", "").strip() or None,
            smtp_password=os.getenv("SMTP_PASSWORD", "").strip() or None,
            smtp_from_email=os.getenv("SMTP_FROM_EMAIL", "").strip() or None,
        )

    def resolve_recipient(self, override: str | None) -> str | None:
        return (override or self.ai_digest_to_email or "").strip() or None

    def validate_email_settings(self, recipient: str | None) -> None:
        if not recipient:
            raise ValueError(
                "No recipient provided. Set AI_DIGEST_TO_EMAIL or pass --recipient."
            )
        required = {
            "SMTP_HOST": self.smtp_host,
            "SMTP_FROM_EMAIL": self.smtp_from_email,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(
                "Missing email configuration for live send: "
                + ", ".join(missing)
            )
