"""Core GAME-style orchestration that is shared by all interfaces."""

from collections.abc import Iterator
import logging

from src.actions import (
    assess_result_usability,
    fetch_page_content,
    format_email,
    prioritize_search_results,
    search_web,
    send_email,
    summarize_source,
    synthesize_final_summary,
)
from src.config import AppConfig, get_app_config
from src.events import record_event
from src.mcp_client import MCPToolClient
from src.models import AgentEvent, AgentRunResult, AgentRunState, EmailSendResult
from src.planner import parse_user_request
from src.utils.files import save_run_artifacts
from src.utils.logging import configure_logging
from src.utils.redaction import redact_exception_message, redact_string


logger = logging.getLogger(__name__)


def _build_result(state: AgentRunState, *, success: bool) -> AgentRunResult:
    return AgentRunResult(
        success=success,
        user_message=state.user_message,
        parsed_request=state.parsed_request,
        selected_results=state.selected_results,
        final_summary=state.final_summary,
        email_result=state.email_result,
        warnings=state.warnings,
        errors=state.errors,
        artifact_paths=state.artifact_paths,
        events=state.events.copy(),
    )


def _source_progress(source_index: int, source_count: int, stage_offset: int) -> int:
    span = max(1, 45 // max(source_count, 1))
    return min(90, 30 + (source_index - 1) * span + stage_offset)


def _format_extraction_warning(result_url: str, raw_warning: str | None) -> str:
    warning_text = (raw_warning or "").strip()
    if not warning_text:
        return f"Could not extract usable text from source: {result_url}."
    if warning_text.startswith(
        (
            "Skipped likely unsupported source type:",
            "Used Tavily search raw content fallback for source:",
            "No usable text returned by Tavily extract for ",
            "Tavily extract returned no matching usable content for ",
            "Tavily extract returned an unexpected response shape for ",
            "Tavily extract tool returned an error for ",
            "Extraction failed for ",
        )
    ):
        return warning_text
    if warning_text.startswith("Fetch failed for "):
        detail = warning_text.split(": ", 1)[1] if ": " in warning_text else warning_text
        return f"Extraction failed for source: {result_url}. {detail}"
    return f"Could not extract usable text from source: {result_url}."


def _zero_source_error_message(warnings: list[str]) -> str:
    combined_warnings = " ".join(warnings)
    if "Tavily extract tool returned an error for " in combined_warnings:
        return (
            "No usable sources could be extracted because the Tavily extract tool "
            "returned errors for every attempted source."
        )
    if "Tavily extract returned an unexpected response shape for " in combined_warnings:
        return (
            "No usable sources could be extracted because Tavily extract returned an "
            "unexpected response shape for every attempted source."
        )
    return "No usable sources could be extracted from the search results."


def run_agent_stream(
    user_message: str,
    dry_run: bool = False,
    *,
    config: AppConfig | None = None,
    mcp_client: MCPToolClient | None = None,
) -> Iterator[AgentEvent]:
    """
    Execute the agent pipeline and yield structured progress events.

    This is the canonical interface consumed by both the CLI and SSE API.
    """

    cfg = config or get_app_config()
    configure_logging(cfg)
    state = AgentRunState(user_message=user_message, dry_run=dry_run)
    tool_client = mcp_client or MCPToolClient(cfg)
    email_body: str | None = None
    secrets = [cfg.tavily_mcp_auth_token]

    try:
        yield record_event(
            state,
            "run_started",
            "start",
            "Agent run started.",
            progress_percent=0,
            data={"user_message": user_message, "dry_run": dry_run},
        )

        state.parsed_request = parse_user_request(user_message, config=cfg)
        yield record_event(
            state,
            "request_parsed",
            "parse_request",
            f"Parsed request for topic '{state.parsed_request.search_topic}'.",
            progress_percent=10,
            data={"parsed_request": state.parsed_request.model_dump(mode="json")},
        )

        target_source_count = min(3, state.parsed_request.num_results)
        candidate_limit = max(cfg.max_search_candidates, target_source_count)
        yield record_event(
            state,
            "search_started",
            "search_web",
            f"Searching the web for '{state.parsed_request.search_topic}'.",
            progress_percent=20,
            data={
                "search_topic": state.parsed_request.search_topic,
                "requested_results": candidate_limit,
                "target_usable_sources": target_source_count,
            },
        )

        all_results = search_web(
            state.parsed_request.search_topic,
            num_results=candidate_limit,
            config=cfg,
            mcp_client=tool_client,
        )
        candidate_results = prioritize_search_results(
            all_results,
            max_candidates=candidate_limit,
        )
        if not candidate_results:
            raise RuntimeError("The MCP search tool returned no usable HTTP/HTTPS results.")

        yield record_event(
            state,
            "search_completed",
            "search_web",
            f"Found {len(candidate_results)} candidate result(s); collecting up to {target_source_count} usable source(s).",
            progress_percent=30,
            data={
                "candidate_results": [
                    result.model_dump(mode="json") for result in candidate_results
                ]
            },
        )

        source_count = len(candidate_results)
        attempted_candidates = 0
        for source_index, result in enumerate(candidate_results, start=1):
            attempted_candidates = source_index
            usability_status, usability_warning = assess_result_usability(result)
            if usability_status == "skip":
                warning = redact_string(usability_warning or f"Skipped source: {result.url}", secrets=secrets)
                state.warnings.append(warning)
                yield record_event(
                    state,
                    "fetch_started",
                    "fetch_source",
                    f"Skipping source {source_index}/{source_count}: {result.title}",
                    progress_percent=_source_progress(source_index, source_count, 0),
                    data={
                        "source_index": source_index,
                        "source_count": source_count,
                        "url": result.url,
                        "rank": result.rank,
                        "skipped": True,
                        "skip_reason": warning,
                    },
                )
                yield record_event(
                    state,
                    "fetch_completed",
                    "fetch_source",
                    f"Skipped source {source_index}/{source_count}.",
                    progress_percent=_source_progress(source_index, source_count, 5),
                    data={
                        "source_index": source_index,
                        "source_count": source_count,
                        "url": result.url,
                        "rank": result.rank,
                        "skipped": True,
                        "skip_reason": warning,
                    },
                )
                continue

            yield record_event(
                state,
                "fetch_started",
                "fetch_source",
                f"Fetching source {source_index}/{source_count}: {result.title}",
                progress_percent=_source_progress(source_index, source_count, 0),
                data={
                    "source_index": source_index,
                    "source_count": source_count,
                    "url": result.url,
                    "rank": result.rank,
                },
            )

            page_content = fetch_page_content(
                result.url,
                query=state.parsed_request.search_topic,
                fallback_title=result.title,
                search_raw_content=result.raw_content,
                config=cfg,
                mcp_client=tool_client,
            )
            warning: str | None = None
            if page_content.warning and not page_content.retrieval_ok:
                warning = redact_string(
                    _format_extraction_warning(result.url, page_content.warning),
                    secrets=secrets,
                )
                state.warnings.append(warning)
            elif page_content.warning:
                warning = redact_string(page_content.warning, secrets=secrets)
                state.warnings.append(warning)

            yield record_event(
                state,
                "fetch_completed",
                "fetch_source",
                (
                    f"Fetched source {source_index}/{source_count}."
                    if page_content.retrieval_ok
                    else f"Fetch completed with warning for source {source_index}/{source_count}."
                ),
                progress_percent=_source_progress(source_index, source_count, 5),
                data={
                    "source_index": source_index,
                    "source_count": source_count,
                    "page_content": page_content.model_dump(mode="json"),
                    "warning": warning,
                },
            )
            if not page_content.retrieval_ok:
                continue

            state.selected_results.append(result)
            state.page_contents.append(page_content)

            source_summary = summarize_source(
                page_content,
                result,
                state.parsed_request.search_topic,
                config=cfg,
            )
            state.source_summaries.append(source_summary)
            yield record_event(
                state,
                "source_summarized",
                "summarize_source",
                f"Summarized source {source_index}/{source_count}.",
                progress_percent=_source_progress(source_index, source_count, 10),
                data={
                    "source_index": source_index,
                    "source_count": source_count,
                    "source_summary": source_summary.model_dump(mode="json"),
                },
            )

            if len(state.selected_results) >= target_source_count:
                break

        if not state.selected_results:
            raise RuntimeError(_zero_source_error_message(state.warnings))

        if len(state.selected_results) < target_source_count:
            state.warnings.append(
                f"Only found {len(state.selected_results)} usable source(s) after checking {attempted_candidates} candidate result(s)."
            )

        yield record_event(
            state,
            "synthesis_started",
            "synthesize",
            "Synthesizing cross-source summary.",
            progress_percent=90,
            data={"source_summary_count": len(state.source_summaries)},
        )

        state.final_summary = synthesize_final_summary(
            state.parsed_request,
            state.source_summaries,
            state.selected_results,
            config=cfg,
        )
        yield record_event(
            state,
            "synthesis_completed",
            "synthesize",
            "Final summary synthesized.",
            progress_percent=94,
            data={"final_summary": state.final_summary.model_dump(mode="json")},
        )

        email_subject, email_body = format_email(state.final_summary, state.parsed_request)
        should_send_email = state.parsed_request.send_email and not dry_run

        if should_send_email:
            yield record_event(
                state,
                "email_started",
                "email",
                f"Sending summary email to {state.parsed_request.recipient_email or 'unconfigured recipient'}.",
                progress_percent=96,
                data={
                    "recipient_email": state.parsed_request.recipient_email,
                    "subject": email_subject,
                },
            )
            state.email_result = send_email(
                state.parsed_request.recipient_email,
                email_subject,
                email_body,
                config=cfg,
                mcp_client=tool_client,
            )
            if state.parsed_request.send_email and not state.email_result.sent:
                state.errors.append(
                    redact_string(
                        state.email_result.provider_message
                        or "Email delivery was requested but did not succeed.",
                        secrets=secrets,
                    )
                    or "Email delivery was requested but did not succeed."
                )
            yield record_event(
                state,
                "email_completed",
                "email",
                "Email send completed." if state.email_result.sent else "Email send did not succeed.",
                progress_percent=97,
                data={"email_result": state.email_result.model_dump(mode="json")},
            )
        else:
            reason = (
                "Dry-run mode enabled; email was rendered and saved locally."
                if dry_run
                else "User requested no email send; email was rendered and saved locally."
            )
            state.email_result = EmailSendResult(
                attempted=False,
                sent=False,
                recipient_email=state.parsed_request.recipient_email,
                subject=email_subject,
                provider_message=reason,
            )

        interim_result = _build_result(state, success=len(state.errors) == 0)
        state.artifact_paths = save_run_artifacts(
            interim_result,
            config=cfg,
            email_body=email_body,
        )
        yield record_event(
            state,
            "artifact_saved",
            "save_artifacts",
            "Run artifacts saved.",
            progress_percent=99,
            data={"artifact_paths": state.artifact_paths},
        )

        final_result = _build_result(state, success=len(state.errors) == 0)
        yield record_event(
            state,
            "run_completed" if final_result.success else "run_failed",
            "complete",
            "Agent run completed successfully."
            if final_result.success
            else "Agent run completed with errors.",
            progress_percent=100,
            data={"result": final_result.model_dump(mode="json")},
        )
    except Exception as exc:
        sanitized_error = redact_exception_message(exc, secrets=secrets)
        logger.error("Agent run failed: %s", sanitized_error)
        state.errors.append(sanitized_error)
        failed_result = _build_result(state, success=False)
        try:
            state.artifact_paths = save_run_artifacts(
                failed_result,
                config=cfg,
                email_body=email_body,
            )
            failed_result = _build_result(state, success=False)
        except Exception as artifact_exc:
            state.warnings.append(f"Could not save failure artifacts: {artifact_exc}")
            failed_result = _build_result(state, success=False)

        yield record_event(
            state,
            "run_failed",
            "error",
            f"Agent run failed: {sanitized_error}",
            progress_percent=100,
            data={"result": failed_result.model_dump(mode="json")},
        )


def run_agent(
    user_message: str,
    dry_run: bool = False,
    *,
    config: AppConfig | None = None,
    mcp_client: MCPToolClient | None = None,
) -> AgentRunResult:
    """Run the agent to completion and return only the final result object."""

    final_result: AgentRunResult | None = None
    for event in run_agent_stream(
        user_message,
        dry_run=dry_run,
        config=config,
        mcp_client=mcp_client,
    ):
        if event.event_type in {"run_completed", "run_failed"} and event.data:
            final_result = AgentRunResult.model_validate(event.data["result"])

    if final_result is None:
        return AgentRunResult(
            success=False,
            user_message=user_message,
            errors=["Agent stream ended before emitting a completion event."],
        )
    return final_result
