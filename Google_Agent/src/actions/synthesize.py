"""Final synthesis and email formatting actions."""

import json

from src.config import AppConfig, get_app_config
from src.models import FinalSummary, ParsedRequest, SearchResult, SourceSummary
from src.utils.llm import call_openai_json
from src.utils.text import truncate_text


def _fallback_final_summary(
    parsed_request: ParsedRequest,
    source_summaries: list[SourceSummary],
    selected_results: list[SearchResult],
) -> FinalSummary:
    if not source_summaries:
        return FinalSummary(
            executive_summary=f"No usable source summaries were produced for '{parsed_request.search_topic}'.",
            source_summaries=[],
            cross_source_takeaway="The run completed without enough retrievable source content to form a cross-source takeaway.",
            sources=selected_results,
        )

    combined = " ".join(summary.summary for summary in source_summaries[:3])
    takeaway_points = [
        summary.key_points[0]
        for summary in source_summaries
        if summary.key_points
    ]
    cross_source_takeaway = (
        " ".join(takeaway_points[:3])
        if takeaway_points
        else "The selected sources are thematically related but do not expose enough shared detail for a stronger synthesis."
    )
    return FinalSummary(
        executive_summary=truncate_text(combined, 1200),
        source_summaries=source_summaries,
        cross_source_takeaway=truncate_text(cross_source_takeaway, 1000),
        sources=selected_results,
    )


def synthesize_final_summary(
    parsed_request: ParsedRequest,
    source_summaries: list[SourceSummary],
    selected_results: list[SearchResult],
    *,
    config: AppConfig | None = None,
) -> FinalSummary:
    """Synthesize a final summary from per-source summaries only."""

    cfg = config or get_app_config()
    if not source_summaries:
        return _fallback_final_summary(parsed_request, source_summaries, selected_results)

    source_payload = [
        {
            "title": summary.title,
            "url": summary.url,
            "summary": summary.summary,
            "key_points": summary.key_points,
            "caveats": summary.caveats,
        }
        for summary in source_summaries
    ]
    user_prompt = truncate_text(
        json.dumps(
            {
                "topic": parsed_request.search_topic,
                "summary_style": parsed_request.summary_style or "concise",
                "sources": source_payload,
            },
            ensure_ascii=True,
        ),
        cfg.max_summary_input_chars,
    )
    system_prompt = (
        "You synthesize a concise, citation-friendly research digest from per-source summaries. "
        "Do not invent claims beyond those summaries. Return one JSON object with keys "
        "executive_summary and cross_source_takeaway."
    )
    payload, error = call_openai_json(
        config=cfg,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.2,
    )
    if payload is None:
        summary = _fallback_final_summary(parsed_request, source_summaries, selected_results)
        if error and summary.source_summaries:
            summary.source_summaries[0].caveats.append(error)
        return summary

    executive_summary = str(payload.get("executive_summary") or "").strip()
    cross_source_takeaway = str(payload.get("cross_source_takeaway") or "").strip()
    if not executive_summary or not cross_source_takeaway:
        return _fallback_final_summary(parsed_request, source_summaries, selected_results)

    return FinalSummary(
        executive_summary=executive_summary,
        source_summaries=source_summaries,
        cross_source_takeaway=cross_source_takeaway,
        sources=selected_results,
    )


def format_email(final_summary: FinalSummary, parsed_request: ParsedRequest) -> tuple[str, str]:
    """Format a plaintext email subject/body from the synthesized summary."""

    subject = f"Research summary: {parsed_request.search_topic}"
    lines = [
        f"Request: {parsed_request.original_message}",
        "",
        "Executive Summary",
        final_summary.executive_summary,
        "",
        "Cross-Source Takeaway",
        final_summary.cross_source_takeaway,
        "",
        "Source Summaries",
    ]

    for index, summary in enumerate(final_summary.source_summaries, start=1):
        lines.extend(
            [
                "",
                f"[{index}] {summary.title or summary.url}",
                f"URL: {summary.url}",
                f"Summary: {summary.summary}",
            ]
        )
        if summary.key_points:
            lines.append("Key points:")
            lines.extend(f"- {point}" for point in summary.key_points)
        if summary.caveats:
            lines.append("Caveats:")
            lines.extend(f"- {caveat}" for caveat in summary.caveats)

    if final_summary.sources:
        lines.extend(["", "Sources"])
        lines.extend(
            f"- [{source.rank}] {source.title} - {source.url}"
            for source in final_summary.sources
        )

    return subject, "\n".join(lines).strip() + "\n"
