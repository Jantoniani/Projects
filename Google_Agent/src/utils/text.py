"""Text cleanup and truncation helpers."""

import re


_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace and trim leading/trailing spaces."""

    return _WHITESPACE_RE.sub(" ", text or "").strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Hard-cap text length while preserving valid strings."""

    clean = text or ""
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 3].rstrip() + "..."


def split_sentences(text: str, limit: int = 5) -> list[str]:
    """Extract up to `limit` readable sentences from text."""

    normalized = normalize_whitespace(text)
    if not normalized:
        return []
    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(normalized) if part.strip()]
    return sentences[:limit]
