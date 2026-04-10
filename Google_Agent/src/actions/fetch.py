"""Fetch readable page content through the configured Tavily extract MCP tool."""

from __future__ import annotations

from typing import Any
import json
import logging
from urllib.parse import urlsplit, urlunsplit

from src.config import AppConfig, get_app_config
from src.mcp_client import MCPToolClient
from src.models import PageContent
from src.utils.redaction import (
    redact_exception_message,
    redact_sensitive_data,
    redact_string,
    summarize_payload_shape,
    to_safe_json,
)
from src.utils.text import normalize_whitespace, truncate_text
from src.utils.urls import is_http_url


logger = logging.getLogger(__name__)

_RESULT_CONTAINER_KEYS = ("results", "items", "data", "payload", "result")
_FAILED_RESULTS_KEYS = ("failed_results", "failedResults")
_MESSAGE_KEYS = ("error", "message", "warning", "detail", "details", "description", "text", "title")
_MIN_USABLE_TEXT_LENGTH = 20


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


def _canonicalize_url(url: str) -> str:
    parsed = urlsplit((url or "").strip())
    path = parsed.path.rstrip("/") or "/"
    return urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, parsed.query, ""))


def _payload_view(payload: Any) -> tuple[Any, str]:
    if isinstance(payload, dict) and payload.get("structuredContent") is not None:
        return payload["structuredContent"], "structuredContent"
    return payload, "root"


def _content_block_types(content_blocks: Any) -> list[str]:
    if not isinstance(content_blocks, list):
        return []

    types: list[str] = []
    for block in content_blocks:
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type:
                types.append(str(block_type))
            elif "json" in block:
                types.append("json")
            elif "text" in block:
                types.append("text")
            else:
                types.append("dict")
            continue
        types.append(type(block).__name__)
    return types


def _preview_value(value: Any, *, secrets: list[str | None]) -> str | None:
    sanitized = redact_sensitive_data(value, secrets=secrets)
    if isinstance(sanitized, str):
        preview = normalize_whitespace(sanitized)
    else:
        preview = normalize_whitespace(json.dumps(sanitized, ensure_ascii=True))
    if not preview:
        return None
    if len(preview) <= 160:
        return preview
    return f"{preview[:157]}..."


def _extract_message_from_value(value: Any, path: str) -> tuple[str, str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        decoded = _decode_jsonish_string(value)
        if decoded is not value:
            return _extract_message_from_value(decoded, f"{path}(json)")
        message = normalize_whitespace(value)
        if message:
            return message, path
        return None
    if isinstance(value, dict):
        for key in _MESSAGE_KEYS:
            if key in value and value[key]:
                extracted = _extract_message_from_value(value[key], f"{path}.{key}")
                if extracted is not None:
                    return extracted
        for key in ("json", "data", "value", "payload"):
            if key in value and value[key] is not None:
                extracted = _extract_message_from_value(value[key], f"{path}.{key}")
                if extracted is not None:
                    return extracted
        if value:
            return json.dumps(summarize_payload_shape(value), ensure_ascii=True), path
        return None
    if isinstance(value, list):
        for index, item in enumerate(value):
            extracted = _extract_message_from_value(item, f"{path}[{index}]")
            if extracted is not None:
                return extracted
        return None

    message = normalize_whitespace(str(value))
    if message:
        return message, path
    return None


def _extract_tool_error(payload: Any, *, secrets: list[str | None]) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(payload, dict) or not bool(payload.get("isError")):
        return None

    content_blocks = payload.get("content")
    extraction_path = "isError"
    message = "Tavily extract tool returned an error but did not include a readable message."

    if isinstance(content_blocks, list):
        for index, block in enumerate(content_blocks):
            extracted = _extract_message_from_value(block, f"content[{index}]")
            if extracted is not None:
                message, extraction_path = extracted
                break

    diagnostics = {
        "is_error": True,
        "content_block_count": len(content_blocks) if isinstance(content_blocks, list) else 0,
        "content_block_types": _content_block_types(content_blocks),
        "error_extraction_path": extraction_path,
        "first_content_preview": (
            _preview_value(content_blocks[0], secrets=secrets)
            if isinstance(content_blocks, list) and content_blocks
            else None
        ),
    }
    return redact_string(message, secrets=secrets), diagnostics


def _find_list_container(value: Any, keys: tuple[str, ...], path: str) -> tuple[list[Any], str] | None:
    if isinstance(value, list):
        return value, path
    if isinstance(value, str):
        decoded = _decode_jsonish_string(value)
        if decoded is not value:
            return _find_list_container(decoded, keys, f"{path}(json)")
        return None
    if not isinstance(value, dict):
        return None

    for key in keys:
        child = value.get(key)
        if child is None:
            continue
        if isinstance(child, list):
            return child, f"{path}.{key}"
        nested = _find_list_container(child, keys, f"{path}.{key}")
        if nested is not None:
            return nested
    return None


def _match_result_item(results: list[Any], url: str) -> tuple[dict[str, Any] | None, str]:
    target_url = _canonicalize_url(url)
    for index, item in enumerate(results):
        if not isinstance(item, dict):
            continue
        item_url = str(item.get("url") or "").strip()
        if item_url and _canonicalize_url(item_url) == target_url:
            return item, f"results[{index}]"
    return None, "none"


def _extract_text(value: Any, *, max_chars: int) -> str:
    text = normalize_whitespace(str(value or ""))
    return truncate_text(text, max_chars)


def _is_usable_text(text: str) -> bool:
    return len(text.strip()) >= _MIN_USABLE_TEXT_LENGTH


def _extract_failed_result_message(
    failed_results: list[Any],
    url: str,
    *,
    secrets: list[str | None],
) -> str | None:
    target_url = _canonicalize_url(url)
    for item in failed_results:
        if not isinstance(item, dict):
            continue
        item_url = str(item.get("url") or "").strip()
        if item_url and _canonicalize_url(item_url) != target_url:
            continue
        extracted = _extract_message_from_value(item, "failed_results[]")
        if extracted is not None:
            message, _ = extracted
            return redact_string(message, secrets=secrets)
    return None


def _search_raw_content_fallback(
    *,
    url: str,
    fallback_title: str | None,
    search_raw_content: str | None,
    max_chars: int,
) -> PageContent | None:
    fallback_text = _extract_text(search_raw_content, max_chars=max_chars)
    if not _is_usable_text(fallback_text):
        return None
    return PageContent(
        url=url,
        title=fallback_title,
        extracted_text=fallback_text,
        retrieval_ok=True,
        warning=f"Used Tavily search raw content fallback for source: {url}.",
    )


def fetch_page_content(
    url: str,
    *,
    query: str | None = None,
    fallback_title: str | None = None,
    search_raw_content: str | None = None,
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

    diagnostics: dict[str, Any] = {
        "input_argument_shape": {"urls": [url]},
        "query_supplied": bool(query),
    }

    try:
        payload = client.call_extract_tool(url, query=query)
    except Exception as exc:
        sanitized_error = redact_exception_message(exc, secrets=secrets)
        diagnostics["transport_error"] = sanitized_error
        logger.warning(
            "Failed to fetch %s: %s diagnostics=%s",
            url,
            sanitized_error,
            to_safe_json(diagnostics, secrets=secrets),
        )
        fallback_page = _search_raw_content_fallback(
            url=url,
            fallback_title=fallback_title,
            search_raw_content=search_raw_content,
            max_chars=cfg.max_source_chars,
        )
        if fallback_page is not None:
            return fallback_page
        return PageContent(
            url=url,
            title=fallback_title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Extraction failed for {url}: {sanitized_error}",
        )

    tool_error = _extract_tool_error(payload, secrets=secrets)
    if tool_error is not None:
        error_message, error_diagnostics = tool_error
        diagnostics.update(error_diagnostics)
        logger.warning(
            "Tavily extract tool error for %s. diagnostics=%s",
            url,
            to_safe_json(diagnostics, secrets=secrets),
        )
        fallback_page = _search_raw_content_fallback(
            url=url,
            fallback_title=fallback_title,
            search_raw_content=search_raw_content,
            max_chars=cfg.max_source_chars,
        )
        if fallback_page is not None:
            return fallback_page
        return PageContent(
            url=url,
            title=fallback_title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Tavily extract tool returned an error for {url}: {error_message}",
        )

    payload_view, payload_path = _payload_view(payload)
    diagnostics["payload_path"] = payload_path
    diagnostics["payload_summary"] = summarize_payload_shape(payload_view)

    results_container = _find_list_container(payload_view, _RESULT_CONTAINER_KEYS, payload_path)
    failed_results_container = _find_list_container(payload_view, _FAILED_RESULTS_KEYS, payload_path)
    results = results_container[0] if results_container is not None else []
    failed_results = failed_results_container[0] if failed_results_container is not None else []

    diagnostics["results_exists"] = results_container is not None
    diagnostics["results_path"] = results_container[1] if results_container is not None else "none"
    diagnostics["results_count"] = len(results)
    diagnostics["failed_results_count"] = len(failed_results)

    matched_item, matched_path = _match_result_item(results, url)
    diagnostics["matched_result_path"] = matched_path

    extracted_text = ""
    title = fallback_title
    if matched_item is not None:
        extracted_text = _extract_text(
            matched_item.get("raw_content") or matched_item.get("content") or matched_item.get("text"),
            max_chars=cfg.max_source_chars,
        )
        diagnostics["raw_content_present"] = bool(matched_item.get("raw_content"))
        diagnostics["extracted_text_length"] = len(extracted_text)
        title = str(matched_item.get("title") or fallback_title or "").strip() or fallback_title
    else:
        diagnostics["raw_content_present"] = False
        diagnostics["extracted_text_length"] = 0

    logger.debug(
        "Extract parse diagnostics for %s: %s",
        url,
        to_safe_json(diagnostics, secrets=secrets),
    )

    if matched_item is not None and _is_usable_text(extracted_text):
        return PageContent(
            url=url,
            title=title,
            extracted_text=extracted_text,
            retrieval_ok=True,
            warning=None,
        )

    fallback_page = _search_raw_content_fallback(
        url=url,
        fallback_title=title or fallback_title,
        search_raw_content=search_raw_content,
        max_chars=cfg.max_source_chars,
    )
    if fallback_page is not None:
        return fallback_page

    failed_message = _extract_failed_result_message(failed_results, url, secrets=secrets)
    if failed_message:
        return PageContent(
            url=url,
            title=title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Extraction failed for {url}: {failed_message}",
        )

    if matched_item is not None:
        return PageContent(
            url=url,
            title=title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"No usable text returned by Tavily extract for {url}.",
        )

    if results_container is not None or failed_results_container is not None:
        return PageContent(
            url=url,
            title=fallback_title,
            extracted_text="",
            retrieval_ok=False,
            warning=f"Tavily extract returned no matching usable content for {url}.",
        )

    return PageContent(
        url=url,
        title=fallback_title,
        extracted_text="",
        retrieval_ok=False,
        warning=f"Tavily extract returned an unexpected response shape for {url}.",
    )
