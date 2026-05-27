from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any


SECRET_ENV_NAMES = (
    "OPENAI_API_KEY",
    "TAVILY_API_KEY",
    "ARIZE_API_KEY",
    "ARIZE_SPACE_ID",
    "SEARCH_API_KEY",
    "SERPAPI_API_KEY",
)

SECRET_KEY_HINTS = (
    "api_key",
    "apikey",
    "token",
    "secret",
    "password",
    "credential",
    "authorization",
    "bearer",
)

OPENAI_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{8,}\b")
TAVILY_KEY_PATTERN = re.compile(r"\btvly-[A-Za-z0-9][A-Za-z0-9_-]{8,}\b")
BEARER_PATTERN = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")
ARIZE_HEADER_PATTERN = re.compile(r"(?i)\b(arize-api-key|arize-space-id)\s*[=:]\s*[^,\s}]+")
ASSIGNMENT_SECRET_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|credential|authorization)\s*[:=]\s*['\"]?([^'\"\s,}]+)"
)


def redact_secret(value: str | None) -> str:
    """Return a safe display form for a secret-like value."""
    if value is None or value == "":
        return "<not_set>"

    value = str(value)
    if len(value) <= 8:
        return "<redacted>"

    if value.startswith(("sk-", "tvly-")) and len(value) > 12:
        return f"{value[:3]}...{value[-4:]}"

    return "<redacted>"


def _known_secret_values() -> list[str]:
    values: list[str] = []
    for name in SECRET_ENV_NAMES:
        value = os.getenv(name)
        if value:
            values.append(value)
    return values


def _redact_string(value: str) -> str:
    sanitized = value

    for secret in _known_secret_values():
        if secret and len(secret) >= 4:
            sanitized = sanitized.replace(secret, "<redacted>")

    sanitized = BEARER_PATTERN.sub("Bearer <redacted>", sanitized)
    sanitized = OPENAI_KEY_PATTERN.sub("<redacted>", sanitized)
    sanitized = TAVILY_KEY_PATTERN.sub("<redacted>", sanitized)
    sanitized = ARIZE_HEADER_PATTERN.sub(lambda match: f"{match.group(1)}=<redacted>", sanitized)

    def replace_assignment(match: re.Match[str]) -> str:
        return f"{match.group(1)}=<redacted>"

    return ASSIGNMENT_SECRET_PATTERN.sub(replace_assignment, sanitized)


def sanitize_for_logging(value: Any) -> Any:
    """Recursively sanitize strings, mappings, lists, and exception messages."""
    if value is None:
        return None

    if isinstance(value, BaseException):
        return _redact_string(str(value))

    if isinstance(value, str):
        return _redact_string(value)

    if isinstance(value, dict):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if any(hint in key_text for hint in SECRET_KEY_HINTS):
                sanitized[key] = "<redacted>" if item else "<not_set>"
            else:
                sanitized[key] = sanitize_for_logging(item)
        return sanitized

    if isinstance(value, list):
        return [sanitize_for_logging(item) for item in value]

    if isinstance(value, tuple):
        return tuple(sanitize_for_logging(item) for item in value)

    if hasattr(value, "model_dump"):
        return sanitize_for_logging(value.model_dump())

    if hasattr(value, "dict") and callable(value.dict):
        return sanitize_for_logging(value.dict())

    return value


def safe_company_slug(company_name: str) -> str:
    normalized = unicodedata.normalize("NFKD", company_name).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", normalized.lower()).strip("_")
    return slug or "account"


def ensure_directory(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def write_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    target = Path(path)
    ensure_directory(target.parent)
    safe_record = sanitize_for_logging(record)
    with target.open("a", encoding="utf-8") as file:
        file.write(json.dumps(safe_record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []

    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def model_to_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict") and callable(value.dict):
        return value.dict()
    if isinstance(value, dict):
        return value
    raise TypeError(f"Cannot convert {type(value).__name__} to dict")


def safe_error_message(error: BaseException | str) -> str:
    return str(sanitize_for_logging(error))
