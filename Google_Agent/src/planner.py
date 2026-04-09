"""Natural-language request parsing into a typed ParsedRequest contract."""

import json
import re

from src.config import AppConfig, get_app_config
from src.models import ParsedRequest
from src.utils.llm import call_openai_json
from src.utils.text import normalize_whitespace


_EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
_NUM_RESULTS_PATTERNS = [
    re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE),
    re.compile(r"\b(\d+)\s+(?:results|sources|articles)\b", re.IGNORECASE),
]
_NO_EMAIL_RE = re.compile(
    r"\b("
    r"do not email|don['’]?t email|dont email|do not send|don['’]?t send|dont send|"
    r"without emailing|without email|skip email|don['’]?t mail|do not mail"
    r")\b",
    re.IGNORECASE,
)


def _extract_recipient_email(message: str, config: AppConfig) -> str | None:
    match = _EMAIL_RE.search(message)
    if match:
        return match.group(0)
    return config.default_recipient_email


def _extract_num_results(message: str) -> int:
    for pattern in _NUM_RESULTS_PATTERNS:
        match = pattern.search(message)
        if match:
            return max(1, min(int(match.group(1)), 10))
    return 3


def _extract_summary_style(message: str) -> str | None:
    lowered = message.lower()
    if any(word in lowered for word in ["brief", "concise", "short"]):
        return "concise"
    if any(word in lowered for word in ["detailed", "in depth", "comprehensive"]):
        return "detailed"
    if any(word in lowered for word in ["bullet", "bulleted"]):
        return "bulleted"
    return None


def _heuristic_search_topic(message: str) -> str:
    topic = normalize_whitespace(message)
    topic = _EMAIL_RE.sub("", topic)
    topic = re.sub(r"\s+and\s+(email|send)\b.*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r",?\s*but\s+do\s*not\s+(email|send)\b.*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r",?\s*but\s+don['’]?t\s+(email|send)\b.*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r",?\s*without\s+emailing\b.*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r",?\s*summarize\b.*$", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"^(find|search for|search|look up|get)\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"^the\s+top\s+(?:\d+\s+)?results\s+on\s+", "", topic, flags=re.IGNORECASE)
    topic = re.sub(r"^top\s+(?:\d+\s+)?results\s+on\s+", "", topic, flags=re.IGNORECASE)
    topic = normalize_whitespace(topic.strip(" ,.-"))
    return topic or normalize_whitespace(message)


def _heuristic_parse(message: str, config: AppConfig, note: str | None = None) -> ParsedRequest:
    notes = [note] if note else ["Parsed with deterministic fallback planner."]
    return ParsedRequest(
        original_message=message,
        search_topic=_heuristic_search_topic(message),
        num_results=_extract_num_results(message),
        send_email=not bool(_NO_EMAIL_RE.search(message)),
        recipient_email=_extract_recipient_email(message, config),
        summary_style=_extract_summary_style(message),
        notes=notes,
    )


def parse_user_request(message: str, config: AppConfig | None = None) -> ParsedRequest:
    """Convert a free-form user request into a strongly typed ParsedRequest."""

    cfg = config or get_app_config()
    clean_message = normalize_whitespace(message)
    if not clean_message:
        raise ValueError("User message cannot be empty.")

    system_prompt = (
        "You parse user requests for a web research + email agent. "
        "Return only one JSON object with keys: original_message, search_topic, num_results, "
        "send_email, recipient_email, summary_style, notes. "
        "Defaults: num_results=3, send_email=true unless the user explicitly asks not to email, "
        "recipient_email may be null if unspecified."
    )
    user_prompt = (
        f"Default recipient email from environment: {cfg.default_recipient_email or 'null'}\n"
        f"User request: {clean_message}\n"
        "Infer the topic to search and whether email should be sent."
    )

    payload, error = call_openai_json(
        config=cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
    )
    if payload is None:
        return _heuristic_parse(clean_message, cfg, note=error)

    payload.setdefault("original_message", clean_message)
    payload.setdefault("search_topic", _heuristic_search_topic(clean_message))
    payload.setdefault("num_results", 3)
    payload.setdefault("send_email", not bool(_NO_EMAIL_RE.search(clean_message)))
    payload.setdefault("recipient_email", _extract_recipient_email(clean_message, cfg))
    payload.setdefault("summary_style", _extract_summary_style(clean_message))
    payload.setdefault("notes", [])
    if not isinstance(payload.get("notes"), list):
        payload["notes"] = [json.dumps(payload["notes"])]
    if payload.get("recipient_email") in {"", "null"}:
        payload["recipient_email"] = None
    return ParsedRequest.model_validate(payload)
