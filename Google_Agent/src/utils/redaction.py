"""Helpers for redacting secrets from logs, errors, and serialized artifacts."""

from __future__ import annotations

from typing import Any, Iterable
import json
import re


_REDACTED = "***REDACTED***"
_TAVILY_QUERY_RE = re.compile(r"([?&]tavilyApiKey=)([^&#\s]+)", re.IGNORECASE)


def _normalized_secrets(secrets: Iterable[str | None] | None = None) -> list[str]:
    values: list[str] = []
    for secret in secrets or []:
        if secret is None:
            continue
        text = str(secret).strip()
        if text:
            values.append(text)
    return values


def redact_string(value: str, *, secrets: Iterable[str | None] | None = None) -> str:
    """Redact Tavily API keys and any explicitly supplied secret values from text."""

    redacted = _TAVILY_QUERY_RE.sub(r"\1" + _REDACTED, value or "")
    for secret in _normalized_secrets(secrets):
        redacted = redacted.replace(secret, _REDACTED)
    return redacted


def redact_sensitive_data(
    value: Any,
    *,
    secrets: Iterable[str | None] | None = None,
) -> Any:
    """Recursively redact secrets from strings, lists, dicts, and model-like objects."""

    if isinstance(value, str):
        return redact_string(value, secrets=secrets)
    if isinstance(value, list):
        return [redact_sensitive_data(item, secrets=secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_sensitive_data(item, secrets=secrets) for item in value)
    if isinstance(value, dict):
        return {
            key: redact_sensitive_data(item, secrets=secrets)
            for key, item in value.items()
        }
    if hasattr(value, "model_dump"):
        return redact_sensitive_data(value.model_dump(mode="json"), secrets=secrets)
    return value


def redact_exception_message(
    exc: BaseException,
    *,
    secrets: Iterable[str | None] | None = None,
) -> str:
    """Return a sanitized exception message safe for logs and artifacts."""

    return redact_string(str(exc), secrets=secrets)


def summarize_payload_shape(
    value: Any,
    *,
    max_keys: int = 8,
    max_list_types: int = 5,
) -> dict[str, Any]:
    """Return a concise structural summary that is safe to log."""

    if value is None:
        return {"type": "none"}
    if isinstance(value, dict):
        keys = sorted(str(key) for key in value.keys())
        summary: dict[str, Any] = {
            "type": "dict",
            "keys": keys[:max_keys],
        }
        for key in ("results", "items", "data", "sources", "structuredContent", "content"):
            if key in value:
                child = value[key]
                if isinstance(child, list):
                    summary[f"{key}_len"] = len(child)
                else:
                    summary[f"{key}_type"] = type(child).__name__
        return summary
    if isinstance(value, list):
        item_types = sorted({type(item).__name__ for item in value})
        return {
            "type": "list",
            "len": len(value),
            "item_types": item_types[:max_list_types],
        }
    if isinstance(value, str):
        text = value.strip()
        return {
            "type": "str",
            "len": len(value),
            "looks_like_json": text.startswith("{") or text.startswith("["),
            "contains_url": "http://" in value or "https://" in value,
        }
    return {"type": type(value).__name__}


def to_safe_json(value: Any, *, secrets: Iterable[str | None] | None = None) -> str:
    """Serialize data to JSON after recursively redacting secrets."""

    return json.dumps(redact_sensitive_data(value, secrets=secrets), ensure_ascii=True)
