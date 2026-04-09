"""Per-source summarization actions."""

import json

from src.config import AppConfig, get_app_config
from src.models import PageContent, SearchResult, SourceSummary
from src.utils.llm import call_openai_json
from src.utils.text import split_sentences, truncate_text


def _fallback_summary(page_content: PageContent, search_result: SearchResult, topic: str) -> SourceSummary:
    if not page_content.retrieval_ok or not page_content.extracted_text:
        return SourceSummary(
            url=search_result.url,
            title=page_content.title or search_result.title,
            summary="Could not retrieve enough readable content to summarize this source.",
            key_points=[],
            caveats=[page_content.warning or "Source content unavailable."],
        )

    sentences = split_sentences(page_content.extracted_text, limit=4)
    summary = " ".join(sentences[:2]) if sentences else f"This source appears relevant to {topic}."
    key_points = sentences[:3] if sentences else [f"Mentions {topic}."]
    caveats = [page_content.warning] if page_content.warning else []
    return SourceSummary(
        url=search_result.url,
        title=page_content.title or search_result.title,
        summary=summary,
        key_points=key_points,
        caveats=caveats,
    )


def summarize_source(
    page_content: PageContent,
    search_result: SearchResult,
    topic: str,
    *,
    config: AppConfig | None = None,
) -> SourceSummary:
    """Summarize a single page using only extracted source text."""

    cfg = config or get_app_config()
    if not page_content.retrieval_ok or not page_content.extracted_text:
        return _fallback_summary(page_content, search_result, topic)

    source_text = truncate_text(page_content.extracted_text, cfg.max_summary_input_chars)
    system_prompt = (
        "Summarize one source for a research digest. Use only the supplied source text. "
        "Return one JSON object with keys: summary, key_points, caveats. "
        "Write concise, faithful summaries and note uncertainty in caveats."
    )
    user_prompt = (
        f"Topic: {topic}\n"
        f"Source title: {page_content.title or search_result.title}\n"
        f"Source URL: {search_result.url}\n"
        f"Source text:\n{source_text}\n"
        "Return JSON only."
    )
    payload, error = call_openai_json(
        config=cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
    )
    if payload is None:
        summary = _fallback_summary(page_content, search_result, topic)
        if error:
            summary.caveats.append(error)
        return summary

    key_points = payload.get("key_points") or []
    if not isinstance(key_points, list):
        key_points = [json.dumps(key_points)]
    caveats = payload.get("caveats") or []
    if not isinstance(caveats, list):
        caveats = [json.dumps(caveats)]
    summary_text = str(payload.get("summary") or "").strip()
    if not summary_text:
        return _fallback_summary(page_content, search_result, topic)

    return SourceSummary(
        url=search_result.url,
        title=page_content.title or search_result.title,
        summary=summary_text,
        key_points=[str(item).strip() for item in key_points if str(item).strip()],
        caveats=[str(item).strip() for item in caveats if str(item).strip()],
    )
