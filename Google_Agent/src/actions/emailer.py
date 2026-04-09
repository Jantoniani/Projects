"""Email delivery action using an MCP email tool."""

import json
import logging

from src.config import AppConfig, get_app_config
from src.mcp_client import MCPToolClient
from src.models import EmailSendResult


logger = logging.getLogger(__name__)


def _format_provider_message(payload: object) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        for key in ("message", "status", "id", "result"):
            if payload.get(key):
                return str(payload[key])
        return json.dumps(payload, ensure_ascii=True)
    return json.dumps(payload, default=str, ensure_ascii=True)


def _normalize_email_result_payload(
    payload: object,
    *,
    recipient_email: str,
    subject: str,
) -> EmailSendResult:
    if isinstance(payload, dict):
        attempted = bool(payload.get("attempted", True))
        sent = bool(payload.get("sent", attempted))
        return EmailSendResult(
            attempted=attempted,
            sent=sent,
            recipient_email=str(payload.get("recipient_email") or recipient_email),
            subject=str(payload.get("subject") or subject),
            provider_message=_format_provider_message(payload),
        )

    return EmailSendResult(
        attempted=True,
        sent=True,
        recipient_email=recipient_email,
        subject=subject,
        provider_message=_format_provider_message(payload),
    )


def send_email(
    recipient_email: str | None,
    subject: str,
    body: str,
    *,
    config: AppConfig | None = None,
    mcp_client: MCPToolClient | None = None,
) -> EmailSendResult:
    """Send a plaintext email through the configured MCP email tool."""

    cfg = config or get_app_config()
    if not recipient_email:
        return EmailSendResult(
            attempted=False,
            sent=False,
            recipient_email=None,
            subject=subject,
            provider_message="No recipient email was configured or inferred.",
        )

    client = mcp_client or MCPToolClient(cfg)
    try:
        payload = client.call_email_tool(recipient_email, subject, body)
        return _normalize_email_result_payload(
            payload,
            recipient_email=recipient_email,
            subject=subject,
        )
    except Exception as exc:
        logger.warning("Email MCP tool call failed: %s", exc)
        return EmailSendResult(
            attempted=True,
            sent=False,
            recipient_email=recipient_email,
            subject=subject,
            provider_message=str(exc),
        )
