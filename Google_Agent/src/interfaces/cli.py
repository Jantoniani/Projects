"""Thin CLI wrapper over the shared agent event stream."""

from typing import Sequence
import argparse

from src.agent import run_agent_stream
from src.models import AgentRunResult


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the web-research email agent from a natural-language request."
    )
    parser.add_argument(
        "positional_message",
        nargs="?",
        help='Natural-language request, e.g. "Find recent AI agent articles and email me a summary".',
    )
    parser.add_argument(
        "--message",
        dest="flag_message",
        help="Natural-language request. Overrides the positional message when provided.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not send email; save rendered output under outputs/ instead.",
    )
    return parser


def _render_event_line(event_type: str, message: str, progress_percent: int | None) -> str:
    progress_label = f"{progress_percent:3d}%" if progress_percent is not None else " -- "
    return f"[{progress_label}] {event_type:<18} {message}"


def _print_final_result(result: AgentRunResult) -> None:
    print("")
    print("Final Result")
    print(f"success: {result.success}")
    if result.parsed_request:
        print(f"topic: {result.parsed_request.search_topic}")
        print(f"email_requested: {result.parsed_request.send_email}")
        print(f"recipient: {result.parsed_request.recipient_email or 'None'}")
    if result.final_summary:
        print("")
        print("Executive Summary")
        print(result.final_summary.executive_summary)
        print("")
        print("Cross-Source Takeaway")
        print(result.final_summary.cross_source_takeaway)
        print("")
        print("Sources")
        for source in result.final_summary.sources:
            print(f"- [{source.rank}] {source.title} - {source.url}")
    if result.artifact_paths:
        print("")
        print("Artifacts")
        for key, path in result.artifact_paths.items():
            print(f"- {key}: {path}")
    if result.warnings:
        print("")
        print("Warnings")
        for warning in result.warnings:
            print(f"- {warning}")
    if result.errors:
        print("")
        print("Errors")
        for error in result.errors:
            print(f"- {error}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    user_message = args.flag_message or args.positional_message
    if not user_message:
        parser.error("Provide a request as a positional message or with --message.")

    final_result: AgentRunResult | None = None
    for event in run_agent_stream(user_message, dry_run=args.dry_run):
        print(_render_event_line(event.event_type, event.message, event.progress_percent))
        if event.event_type in {"run_completed", "run_failed"} and event.data:
            final_result = AgentRunResult.model_validate(event.data["result"])

    if final_result is None:
        print("Agent run ended without a final result event.")
        return 1

    _print_final_result(final_result)
    return 0 if final_result.success else 1
