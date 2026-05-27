from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

from src.config import AppConfig
from src.memory import load_sample_accounts
from src.models import Source
from src.utils import safe_error_message, sanitize_for_logging


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def search_company_context(
    company_name: str,
    company_website: str | None = None,
    config: AppConfig | None = None,
    user_notes: str | None = None,
) -> list[Source]:
    """Gather concise company context from Tavily when configured, otherwise local mock context."""
    config = config or AppConfig.from_env()

    if config.search_provider == "tavily" and config.tavily_api_key:
        try:
            return _search_tavily(company_name, company_website, config)
        except Exception:
            return _mock_company_context(
                company_name=company_name,
                company_website=company_website,
                config=config,
                user_notes=user_notes,
                fallback_note="Search provider failed; using local/user-provided context.",
            )

    return _mock_company_context(
        company_name=company_name,
        company_website=company_website,
        config=config,
        user_notes=user_notes,
    )


def _search_tavily(company_name: str, company_website: str | None, config: AppConfig) -> list[Source]:
    query = f"{company_name} AI ML product observability evaluation monitoring"
    if company_website:
        query = f"{query} site:{company_website.replace('https://', '').replace('http://', '').strip('/')}"

    payload = json.dumps(
        {
            "api_key": config.tavily_api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": 5,
            "include_answer": False,
        }
    ).encode("utf-8")

    request = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Tavily search failed: {safe_error_message(exc)}") from exc

    sources: list[Source] = []
    for result in body.get("results", [])[:5]:
        sources.append(
            Source(
                title=result.get("title") or f"Search result for {company_name}",
                url=result.get("url"),
                snippet=(result.get("content") or "")[:1200],
                source_type="web_search",
                retrieved_at=_utc_now(),
            )
        )
    return sources or [
        Source(
            title=f"No search results for {company_name}",
            url=company_website,
            snippet="No concise public context was returned by the configured search provider.",
            source_type="web_search",
            retrieved_at=_utc_now(),
        )
    ]


def _mock_company_context(
    company_name: str,
    company_website: str | None,
    config: AppConfig,
    user_notes: str | None,
    fallback_note: str | None = None,
) -> list[Source]:
    samples = load_sample_accounts(config.sample_accounts_path)
    name_key = company_name.strip().lower()
    website_key = (company_website or "").strip().lower()

    matched: dict[str, Any] | None = None
    for sample in samples:
        sample_name = str(sample.get("company_name", "")).strip().lower()
        sample_site = str(sample.get("company_website", "")).strip().lower()
        if sample_name == name_key or (website_key and sample_site == website_key):
            matched = sample
            break

    sources: list[Source] = []
    if matched:
        for item in matched.get("mock_context", []):
            sources.append(
                Source(
                    title=item.get("title", f"Mock context for {company_name}"),
                    url=item.get("url") or matched.get("company_website"),
                    snippet=item.get("snippet", ""),
                    source_type=item.get("source_type", "mock_context"),
                    retrieved_at=_utc_now(),
                )
            )

    if user_notes:
        sources.append(
            Source(
                title=f"User-provided notes for {company_name}",
                url=company_website,
                snippet=str(sanitize_for_logging(user_notes))[:1200],
                source_type="user_notes",
                retrieved_at=_utc_now(),
            )
        )

    if fallback_note:
        sources.append(
            Source(
                title="Search fallback note",
                url=None,
                snippet=fallback_note,
                source_type="system_note",
                retrieved_at=_utc_now(),
            )
        )

    if not sources:
        sources.append(
            Source(
                title=f"Limited context for {company_name}",
                url=company_website,
                snippet=(
                    "No search provider is configured and the account was not found in sample data. "
                    "Use user_notes to provide public or first-party context."
                ),
                source_type="mock_context",
                retrieved_at=_utc_now(),
            )
        )
    return sources


def call_model_json(messages: list[dict[str, str]], config: AppConfig) -> dict[str, Any] | None:
    """Centralized OpenAI JSON helper. Returns None when no API key is configured."""
    if not config.openai_api_key:
        return None

    try:
        from openai import OpenAI

        client = OpenAI(api_key=config.openai_api_key)
        response = client.chat.completions.create(
            model=config.openai_model,
            messages=messages,
            temperature=config.openai_temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)
    except Exception as exc:
        raise RuntimeError(f"OpenAI model call failed: {safe_error_message(exc)}") from exc
