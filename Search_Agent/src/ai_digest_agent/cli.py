from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from pydantic import BaseModel

from .config import Settings
from .workflow import run_agent


def _model_to_data(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, list):
        return [_model_to_data(item) for item in value]
    if isinstance(value, dict):
        return {key: _model_to_data(item) for key, item in value.items()}
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-digest-agent",
        description="Triggered AI digest agent built with LangGraph.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run the triggered digest workflow.")
    run_parser.add_argument("--query", help="Search query for recent AI updates.")
    run_parser.add_argument(
        "--max-results",
        type=int,
        help="Maximum number of Google results to include.",
    )
    run_parser.add_argument(
        "--recipient",
        help="Override the configured destination email address.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build the digest without sending email.",
    )
    run_parser.add_argument(
        "--print-email",
        action="store_true",
        help="Print the plain text email body to stdout.",
    )
    run_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the final graph state as JSON.",
    )
    run_parser.add_argument(
        "--dotenv-path",
        help="Optional path to a .env file.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command != "run":
        parser.error("Unknown command")

    try:
        settings = Settings.from_env(args.dotenv_path)
        result = run_agent(
            settings,
            query=args.query,
            max_results=args.max_results,
            recipient=args.recipient,
            dry_run=args.dry_run,
            trigger_source="cli",
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.print_email:
        payload = result.get("email_payload")
        if payload is not None:
            print(payload.text_body)

    if args.json:
        print(json.dumps(_model_to_data(result), indent=2))
    elif not args.print_email:
        email_result = result.get("email_result")
        recipient = None if email_result is None else email_result.recipient
        status = "dry-run preview generated" if args.dry_run else "email sent"
        print(f"{status} for query: {result['query']}")
        if recipient:
            print(f"recipient: {recipient}")

    return 0
