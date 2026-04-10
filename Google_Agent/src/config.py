"""Application configuration loaded from environment variables."""

from pathlib import Path
import os

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AppConfig(BaseModel):
    """Runtime settings for the agent pipeline and interfaces."""

    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    default_recipient_email: str | None = None
    tavily_mcp_server_url: str | None = None
    tavily_mcp_auth_token: str | None = None
    search_mcp_server_command: str | None = None
    email_mcp_server_command: str | None = None
    search_tool_name: str = "tavily_search"
    extract_tool_name: str = "tavily_extract"
    email_tool_name: str = "send_email"
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_username: str | None = None
    smtp_password: str | None = None
    smtp_from_email: str | None = None
    smtp_use_tls: bool = True
    request_timeout_seconds: int = 20
    max_search_candidates: int = 8
    max_source_chars: int = 12_000
    max_summary_input_chars: int = 8_000
    log_level: str = "INFO"
    outputs_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "outputs")

    @field_validator(
        "smtp_port",
        "request_timeout_seconds",
        "max_search_candidates",
        "max_source_chars",
        "max_summary_input_chars",
    )
    @classmethod
    def _validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Value must be greater than zero.")
        return value

    @field_validator("tavily_mcp_server_url")
    @classmethod
    def _validate_optional_http_url(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not value.startswith(("http://", "https://")):
            raise ValueError("TAVILY_MCP_SERVER_URL must start with http:// or https://.")
        return value

    @field_validator("default_recipient_email", "smtp_from_email")
    @classmethod
    def _validate_optional_email(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("Email values must look like an email address.")
        return value

    @field_validator("smtp_use_tls", mode="before")
    @classmethod
    def _coerce_bool(cls, value: bool | str | None) -> bool:
        if isinstance(value, bool):
            return value
        if value is None:
            return True
        return str(value).strip().lower() in {"1", "true", "yes", "on"}


def get_app_config() -> AppConfig:
    """Load configuration from `.env` and process environment variables."""

    load_dotenv(PROJECT_ROOT / ".env")
    return AppConfig(
        openai_api_key=os.getenv("OPENAI_API_KEY") or None,
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        default_recipient_email=os.getenv("DEFAULT_RECIPIENT_EMAIL") or None,
        tavily_mcp_server_url=os.getenv("TAVILY_MCP_SERVER_URL") or None,
        tavily_mcp_auth_token=os.getenv("TAVILY_MCP_AUTH_TOKEN") or None,
        search_mcp_server_command=os.getenv("SEARCH_MCP_SERVER_COMMAND") or None,
        email_mcp_server_command=os.getenv("EMAIL_MCP_SERVER_COMMAND") or None,
        search_tool_name=os.getenv("SEARCH_TOOL_NAME", "tavily_search"),
        extract_tool_name=os.getenv("EXTRACT_TOOL_NAME", "tavily_extract"),
        email_tool_name=os.getenv("EMAIL_TOOL_NAME", "send_email"),
        smtp_host=os.getenv("SMTP_HOST") or None,
        smtp_port=int(os.getenv("SMTP_PORT", "587")),
        smtp_username=os.getenv("SMTP_USERNAME") or None,
        smtp_password=os.getenv("SMTP_PASSWORD") or None,
        smtp_from_email=os.getenv("SMTP_FROM_EMAIL") or None,
        smtp_use_tls=os.getenv("SMTP_USE_TLS", "true"),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20")),
        max_search_candidates=int(os.getenv("MAX_SEARCH_CANDIDATES", "8")),
        max_source_chars=int(os.getenv("MAX_SOURCE_CHARS", "12000")),
        max_summary_input_chars=int(os.getenv("MAX_SUMMARY_INPUT_CHARS", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
