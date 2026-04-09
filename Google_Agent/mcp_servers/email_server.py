"""Local stdio MCP server that sends plaintext email via SMTP."""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path
from typing import Any
import logging
import os
import smtplib
import sys

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP


PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger("mcp_servers.email_server")
mcp = FastMCP("local-email-server", json_response=True)


@dataclass(slots=True)
class SMTPSettings:
    """SMTP settings used by the email MCP server."""

    host: str | None
    port: int
    username: str | None
    password: str | None
    from_email: str | None
    use_tls: bool
    timeout_seconds: int = 20


def configure_stderr_logging() -> None:
    """Configure stderr-only logging so stdout stays clean for MCP traffic."""

    logging.basicConfig(
        level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
        stream=sys.stderr,
    )


def _coerce_bool(value: str | bool | None, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def load_smtp_settings() -> SMTPSettings:
    """Load SMTP settings from the project's environment file."""

    load_dotenv(PROJECT_ROOT / ".env")
    return SMTPSettings(
        host=os.getenv("SMTP_HOST") or None,
        port=int(os.getenv("SMTP_PORT", "587")),
        username=os.getenv("SMTP_USERNAME") or None,
        password=os.getenv("SMTP_PASSWORD") or None,
        from_email=os.getenv("SMTP_FROM_EMAIL") or None,
        use_tls=_coerce_bool(os.getenv("SMTP_USE_TLS", "true"), default=True),
        timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "20")),
    )


def send_email_via_smtp(
    to: str,
    subject: str,
    body: str,
    *,
    settings: SMTPSettings | None = None,
) -> dict[str, Any]:
    """Send a plaintext email and return a structured status payload."""

    smtp_settings = settings or load_smtp_settings()
    if not smtp_settings.host:
        return {
            "attempted": False,
            "sent": False,
            "recipient_email": to,
            "subject": subject,
            "provider_message": "SMTP_HOST is not configured.",
        }
    if not smtp_settings.from_email:
        return {
            "attempted": False,
            "sent": False,
            "recipient_email": to,
            "subject": subject,
            "provider_message": "SMTP_FROM_EMAIL is not configured.",
        }

    message = EmailMessage()
    message["From"] = smtp_settings.from_email
    message["To"] = to
    message["Subject"] = subject
    message.set_content(body)

    try:
        with smtplib.SMTP(
            smtp_settings.host,
            smtp_settings.port,
            timeout=smtp_settings.timeout_seconds,
        ) as smtp:
            smtp.ehlo()
            if smtp_settings.use_tls:
                smtp.starttls()
                smtp.ehlo()
            if smtp_settings.username:
                smtp.login(smtp_settings.username, smtp_settings.password or "")
            smtp.send_message(message)
        logger.info("Sent email to %s via SMTP host %s", to, smtp_settings.host)
        return {
            "attempted": True,
            "sent": True,
            "recipient_email": to,
            "subject": subject,
            "provider_message": f"Email sent via SMTP host {smtp_settings.host}.",
        }
    except Exception as exc:
        logger.exception("Failed to send email to %s", to)
        return {
            "attempted": True,
            "sent": False,
            "recipient_email": to,
            "subject": subject,
            "provider_message": str(exc),
        }


@mcp.tool()
def send_email(to: str, subject: str, body: str) -> dict[str, Any]:
    """Send a plaintext email through SMTP and return a structured result."""

    return send_email_via_smtp(to=to, subject=subject, body=body)


def main() -> None:
    """Run the local email MCP server over stdio."""

    configure_stderr_logging()
    load_dotenv(PROJECT_ROOT / ".env")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
