"""Fetch readable page content through the configured Tavily extract MCP tool."""

from __future__ import annotations

from typing import Any
import json
import logging

from src.config import AppConfig, get_app_config
from src.mcp_client import MCPToolClient
from src.models import PageContent
from src.utils.redaction import (
    redact_exception_message,
    redact_string,
    summarize_payload_shape,
    to_safe_json,
)
from src.utils.text import normalize_whitespace, truncate_text
from src.utils.urls import is_http_url


logger = logging.getLogger(__name__)


def _decode_jsonish_string(value: str) -> Any:
    stripped = (value or "").strip()
    if not stripped:
        return ""
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def _extract_result_item(payload: Any, url: str) -> dict[str, Any] | None:
    if isinstance(payload, str):
        decoded = _decode_jsonish_string(payload)
        if decoded is not payload:
            return _extract_result_item(decoded, url)
        return None
    if isinstance(payload, dict):
        if payload.get("url") == url:
            return payload
        for key in ("results", "items", "data", "structuredContent", "content", "result", "payload"):
            if key in payload:
                found = _extract_result_item(payload[key], url)
                if found is not None:
                    return found
        for key in ("text", "json", "value"):
            if key in payload:
                found = _extract_result_item(payload[key], url)
                if found is not None:
                    return found
    if isinstance(payload, list):
        for item in payload:
            found = _extract_result_item(item, url)
            if found is not None:
                return found
    return None


def _extract_warning(payload: Any, url: str, *, secrets: list[str | None]) -> str | None:
    if not isinstance(payload, dict):
        return None
    failed_results = payload.get("failed_results")
    if isinstance(failed_results, list):
        for item in failed_results:
            if not isinstance(item, dict):
                continue
            if item.get("url") != url:
                continue
            for key in ("error", "message", "warning"):
                if item.get(key):
                    return redact_string(str(item[key]), secrets=secrets)
    for key in ("error", "message", "warning"):
        if payload.get(key):
            return redact_string(str(payload[key]), secrets=secrets)
    return None


def fetch_page_content(
    url: str,
    *,
    query: str | None = None,
    fallback_title: str | None = None,
    config: AppConfig | None = None,
    mcp_client: MCPToolClient | None = None,
) -> PageContent:
    """Retrieve readable page text through Tavily's extract MCP tool."""

    cfg = config or get_app_config()
    client = mcp_client or MCPToolClient(cfg)
    secrets = [cfg.tavily_mcp_auth_token]
    if not is_http_url(url):
        return PageContent(
            url="https://invalid.local",
            title=None,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Invalid URL skipped: {url}",
        )

    try:
        payload = client.call_extract_tool(url, query=query)
        logger.debug(
            "Extract payload summary for %s: %s",
            url,
            to_safe_json(summarize_payload_shape(payload), secrets=secrets),
        )
        extracted_item = _extract_result_item(payload, url)
        warning = _extract_warning(payload, url, secrets=secrets)

        if extracted_item is None:
            return PageContent(
                url=url,
                title=fallback_title,
                extracted_text="",
                retrieval_ok=False,
                warning=warning or f"Tavily extract returned no usable content for {url}.",
            )

        extracted_text = normalize_whitespace(
            str(
                extracted_item.get("raw_content")
                or extracted_item.get("content")
                or extracted_item.get("text")
                or ""
            )
        )
        extracted_text = truncate_text(extracted_text, cfg.max_source_chars)
        if not extracted_text:
            return PageContent(
                url=url,
                title=str(extracted_item.get("title") or fallback_title or "").strip() or fallback_title,
                extracted_text="",
                retrieval_ok=False,
                warning=warning or "No readable text could be extracted from this page.",
            )
        return PageContent(
            url=url,
            title=str(extracted_item.get("title") or fallback_title or "").strip() or fallback_title,
            extracted_text=extracted_text,
            retrieval_ok=True,
            warning=warning,
        )
    except Exception as exc:
        sanitized_error = redact_exception_message(exc, secrets=secrets)
        logger.warning("Failed to fetch %s: %s", url, sanitized_error)
        return PageContent(
            url=url,
            title=fallback_title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Fetch failed for {url}: {sanitized_error}",
        )
