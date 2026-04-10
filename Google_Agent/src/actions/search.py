"""Search actions backed by an MCP search tool."""

from __future__ import annotations

from typing import Any
import json
import logging
from urllib.parse import urlparse

from src.config import AppConfig, get_app_config
from src.mcp_client import MCPToolClient, extract_urls_from_text
from src.models import SearchResult
from src.utils.redaction import (
    redact_sensitive_data,
    redact_string,
    summarize_payload_shape,
    to_safe_json,
)
from src.utils.text import normalize_whitespace
from src.utils.urls import is_http_url


logger = logging.getLogger(__name__)
_RESULT_COLLECTION_KEYS = (
    "results",
    "items",
    "data",
    "sources",
    "structuredContent",
    "content",
    "result",
    "payload",
)
_TEXT_CONTAINER_KEYS = ("text", "json", "value")
_OBJECT_CONTENT_KEYS = (
    "json",
    "data",
    "value",
    "result",
    "results",
    "payload",
    "structuredContent",
    "parsed",
)
_TOP_LEVEL_RESULT_KEYS = ("results", "items", "data", "sources", "result", "payload")
_ERROR_MESSAGE_KEYS = (
    "error",
    "message",
    "detail",
    "details",
    "provider_message",
    "description",
    "text",
    "title",
)
_PREVIEW_MAX_CHARS = 160
_KNOWN_UNSUPPORTED_HOSTS = ("youtube.com", "youtu.be")
_LOWER_CONFIDENCE_HOSTS = ("medium.com",)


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


def _looks_like_result_item(raw_item: dict[str, Any]) -> bool:
    return any(raw_item.get(key) for key in ("url", "link", "href"))


def _hostname(url: str) -> str:
    hostname = (urlparse(url).hostname or "").lower()
    if hostname.startswith("www."):
        return hostname[4:]
    return hostname


def _host_matches(hostname: str, suffixes: tuple[str, ...]) -> bool:
    return any(hostname == suffix or hostname.endswith(f".{suffix}") for suffix in suffixes)


def assess_result_usability(result: SearchResult) -> tuple[str, str | None]:
    """
    Classify a search result for extraction usability.

    Returns one of:
    - ``skip`` for known unsupported/low-value sources to avoid extracting
    - ``lower_confidence`` for sources we can still try, but after stronger candidates
    - ``normal`` for standard candidates
    """

    hostname = _hostname(result.url)
    if _host_matches(hostname, _KNOWN_UNSUPPORTED_HOSTS):
        return (
            "skip",
            f"Skipped likely unsupported source type: YouTube page ({result.url}).",
        )
    if _host_matches(hostname, _LOWER_CONFIDENCE_HOSTS):
        return "lower_confidence", None
    return "normal", None


def prioritize_search_results(
    results: list[SearchResult],
    *,
    max_candidates: int | None = None,
) -> list[SearchResult]:
    """Prioritize more extractable sources while preserving rank within each tier."""

    priority_order = {"normal": 0, "lower_confidence": 1, "skip": 2}
    prioritized = sorted(
        results,
        key=lambda result: (
            priority_order.get(assess_result_usability(result)[0], 99),
            result.rank,
        ),
    )
    if max_candidates is None:
        return prioritized
    return prioritized[:max_candidates]


def _payload_diagnostics(payload: Any) -> dict[str, Any]:
    diagnostics = {"raw_result_type": type(payload).__name__}
    if isinstance(payload, dict):
        diagnostics["top_level_keys"] = sorted(str(key) for key in payload.keys())
        diagnostics["has_structured_content"] = "structuredContent" in payload
        diagnostics["has_content"] = "content" in payload
        diagnostics["is_error"] = bool(payload.get("isError"))
        if isinstance(payload.get("content"), list):
            diagnostics["content_block_count"] = len(payload["content"])
            diagnostics["content_block_types"] = _content_block_types(payload["content"])
    elif isinstance(payload, list):
        diagnostics["top_level_list_len"] = len(payload)
    elif isinstance(payload, str):
        diagnostics["string_length"] = len(payload)
    diagnostics["payload_summary"] = summarize_payload_shape(payload)
    return diagnostics


def _content_block_types(content_blocks: list[Any]) -> list[str]:
    types: list[str] = []
    for block in content_blocks:
        if isinstance(block, dict):
            block_type = block.get("type")
            if block_type:
                types.append(str(block_type))
                continue
            for key in _OBJECT_CONTENT_KEYS + _TEXT_CONTAINER_KEYS:
                if key in block:
                    types.append(key)
                    break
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
        preview = json.dumps(sanitized, ensure_ascii=True)
    preview = normalize_whitespace(preview)
    if not preview:
        return None
    if len(preview) <= _PREVIEW_MAX_CHARS:
        return preview
    return f"{preview[: _PREVIEW_MAX_CHARS - 3]}..."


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
        for key in _ERROR_MESSAGE_KEYS:
            if key in value and value[key]:
                extracted = _extract_message_from_value(value[key], f"{path}.{key}")
                if extracted is not None:
                    return extracted
        for key in _OBJECT_CONTENT_KEYS + _TEXT_CONTAINER_KEYS:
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
    message = "Tavily MCP tool returned an error but did not include a readable message."

    if isinstance(content_blocks, list):
        for index, block in enumerate(content_blocks):
            extracted = _extract_message_from_value(block, f"content[{index}]")
            if extracted is not None:
                message, extraction_path = extracted
                break

    diagnostics = _payload_diagnostics(payload)
    diagnostics["error_extraction_path"] = extraction_path
    diagnostics["first_content_preview"] = (
        _preview_value(content_blocks[0], secrets=secrets)
        if isinstance(content_blocks, list) and content_blocks
        else None
    )
    return redact_string(message, secrets=secrets), diagnostics


def _contains_result_container(value: Any) -> bool:
    if isinstance(value, SearchResult):
        return True
    if isinstance(value, list):
        return any(_contains_result_container(item) for item in value)
    if isinstance(value, str):
        decoded = _decode_jsonish_string(value)
        if decoded is not value:
            return _contains_result_container(decoded)
        return False
    if not isinstance(value, dict):
        return False
    if _looks_like_result_item(value):
        return True
    if any(key in value for key in _TOP_LEVEL_RESULT_KEYS):
        return True
    if "structuredContent" in value:
        return True
    if "content" in value:
        return any(_contains_result_container(item) for item in value.get("content", []))
    return any(
        _contains_result_container(item)
        for key, item in value.items()
        if key in _RESULT_COLLECTION_KEYS or key in _TEXT_CONTAINER_KEYS or key in _OBJECT_CONTENT_KEYS
    )


def _preferred_candidate_roots(payload: Any) -> list[tuple[str, Any]]:
    """Return candidate payload roots in the order we want to inspect them."""

    roots: list[tuple[str, Any]] = []

    if isinstance(payload, dict):
        structured_content = payload.get("structuredContent")
        if structured_content is not None:
            roots.append(("structuredContent", structured_content))

        content = payload.get("content")
        if isinstance(content, list):
            for index, block in enumerate(content):
                if isinstance(block, dict):
                    for key in _OBJECT_CONTENT_KEYS:
                        value = block.get(key)
                        if value is not None:
                            roots.append((f"content[{index}].{key}", value))

                    text_value = block.get("text")
                    if isinstance(text_value, str):
                        decoded = _decode_jsonish_string(text_value)
                        if decoded is not text_value:
                            roots.append((f"content[{index}].text(json)", decoded))
                else:
                    roots.append((f"content[{index}]", block))

        for key in _TOP_LEVEL_RESULT_KEYS:
            value = payload.get(key)
            if value is not None:
                roots.append((key, value))

        roots.append(("root", payload))
        return roots

    if isinstance(payload, list):
        return [("root_list", payload)]

    if isinstance(payload, str):
        decoded = _decode_jsonish_string(payload)
        if decoded is not payload:
            return [("root_text(json)", decoded), ("root_text", payload)]
        return [("root_text", payload)]

    return [("root", payload)]


def _iter_candidate_items(payload: Any) -> list[Any]:
    """Recursively collect candidate search result items from common MCP payload shapes."""

    candidates: list[Any] = []

    def _collect(value: Any) -> None:
        if value is None:
            return
        if isinstance(value, SearchResult):
            candidates.append(value)
            return
        if isinstance(value, list):
            for item in value:
                _collect(item)
            return
        if isinstance(value, str):
            decoded = _decode_jsonish_string(value)
            if decoded is not value:
                _collect(decoded)
                return
            text = normalize_whitespace(value)
            urls = extract_urls_from_text(text)
            for url in urls:
                if url != text:
                    continue
                candidates.append({"title": url, "url": url, "snippet": None})
            return
        if not isinstance(value, dict):
            return

        if _looks_like_result_item(value):
            candidates.append(value)

        for key in _RESULT_COLLECTION_KEYS:
            if key in value:
                _collect(value[key])

        for key in _TEXT_CONTAINER_KEYS:
            if key in value:
                _collect(value[key])

        if "href" in value and value["href"]:
            candidates.append(value)

    _collect(payload)
    return candidates


def _normalize_candidate_items(candidate_items: list[Any]) -> list[SearchResult]:
    normalized_results: list[SearchResult] = []
    seen_urls: set[str] = set()

    for idx, raw_item in enumerate(candidate_items, start=1):
        parsed = _to_search_result(raw_item, idx)
        if parsed is not None and parsed.url not in seen_urls:
            seen_urls.add(parsed.url)
            normalized_results.append(parsed)

    return normalized_results


def _to_search_result(raw_item: Any, rank: int) -> SearchResult | None:
    if isinstance(raw_item, SearchResult):
        return raw_item
    if isinstance(raw_item, str):
        text = normalize_whitespace(raw_item)
        if is_http_url(text):
            return SearchResult(title=text, url=text, snippet=None, rank=rank)
        return None
    if not isinstance(raw_item, dict):
        return None

    url = normalize_whitespace(
        str(raw_item.get("url") or raw_item.get("link") or raw_item.get("href") or "")
    )
    title = normalize_whitespace(
        str(raw_item.get("title") or raw_item.get("name") or raw_item.get("source") or url or f"Result {rank}")
    )
    snippet_value = (
        raw_item.get("snippet")
        or raw_item.get("description")
        or raw_item.get("summary")
        or raw_item.get("content")
        or raw_item.get("text")
    )
    snippet = normalize_whitespace(str(snippet_value)) if snippet_value else None
    raw_content_value = raw_item.get("raw_content")
    raw_content = (
        normalize_whitespace(str(raw_content_value))
        if raw_content_value
        else None
    )
    item_rank = int(raw_item.get("rank") or raw_item.get("position") or rank)
    if not is_http_url(url):
        return None
    return SearchResult(
        title=title,
        url=url,
        snippet=snippet,
        raw_content=raw_content,
        rank=item_rank,
    )


def search_web(
    topic: str,
    *,
    num_results: int = 3,
    config: AppConfig | None = None,
    mcp_client: MCPToolClient | None = None,
) -> list[SearchResult]:
    """Search for the topic using the configured MCP search tool."""

    cfg = config or get_app_config()
    client = mcp_client or MCPToolClient(cfg)
    secrets = [cfg.tavily_mcp_auth_token]

    payload = client.call_search_tool(topic, num_results)
    diagnostics = _payload_diagnostics(payload)

    tool_error = _extract_tool_error(payload, secrets=secrets)
    if tool_error is not None:
        error_message, error_diagnostics = tool_error
        logger.warning(
            "Tavily MCP search tool error. diagnostics=%s",
            to_safe_json(error_diagnostics, secrets=secrets),
        )
        raise RuntimeError(
            redact_string(
                f"Tavily MCP search tool returned an error: {error_message}",
                secrets=secrets,
            )
        )

    normalized_results: list[SearchResult] = []
    candidate_items: list[Any] = []
    extraction_path = "none"
    seen_paths: set[str] = set()

    for path, candidate_root in _preferred_candidate_roots(payload):
        if path in seen_paths:
            continue
        seen_paths.add(path)

        path_candidate_items = _iter_candidate_items(candidate_root)
        path_results = _normalize_candidate_items(path_candidate_items)
        if path_candidate_items and extraction_path == "none":
            extraction_path = path
            candidate_items = path_candidate_items
        if path_results:
            extraction_path = path
            candidate_items = path_candidate_items
            normalized_results = path_results
            break

    diagnostics["extraction_path"] = extraction_path
    diagnostics["candidate_item_count"] = len(candidate_items)
    diagnostics["valid_result_count"] = len(normalized_results)
    logger.debug(
        "Search parse diagnostics: %s",
        to_safe_json(diagnostics, secrets=secrets),
    )

    if not normalized_results:
        failure_diagnostics = json.dumps(
            redact_sensitive_data(diagnostics, secrets=secrets),
            ensure_ascii=True,
        )
        if candidate_items or _contains_result_container(payload):
            logger.warning(
                "Tavily search succeeded but returned no usable HTTP/HTTPS results. diagnostics=%s",
                to_safe_json(diagnostics, secrets=secrets),
            )
            raise RuntimeError(
                redact_string(
                    f"Tavily search succeeded but returned no usable HTTP/HTTPS results. {failure_diagnostics}",
                    secrets=secrets,
                )
            )

        logger.warning(
            "Tavily search returned an unexpected payload shape. diagnostics=%s",
            to_safe_json(diagnostics, secrets=secrets),
        )
        raise RuntimeError(
            redact_string(
                f"Tavily search returned an unexpected payload shape. {failure_diagnostics}",
                secrets=secrets,
            )
        )

    logger.info(
        "Normalized %d Tavily search result(s) from %d candidate item(s) using %s.",
        len(normalized_results),
        len(candidate_items),
        extraction_path,
    )
    return normalized_results


def select_top_results(results: list[SearchResult], k: int = 3) -> list[SearchResult]:
    """Select the top-k ranked unique URLs deterministically."""

    selected: list[SearchResult] = []
    seen_urls: set[str] = set()
    for result in sorted(results, key=lambda item: item.rank):
        if result.url in seen_urls:
            continue
        seen_urls.add(result.url)
        selected.append(result)
        if len(selected) >= k:
            break
    return selected
