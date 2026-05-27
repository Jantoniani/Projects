from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.agent import AgentRunResult, run_account_research
from src.config import AppConfig
from src.models import AccountInput
from src.tracing import setup_arize_tracing
from src.utils import read_jsonl, safe_error_message, sanitize_for_logging


def safe_print(value: Any = "") -> None:
    print(sanitize_for_logging(value))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the GTM Account Research Agent.")
    parser.add_argument("--company", help="Target account name.")
    parser.add_argument("--website", help="Optional company website.")
    parser.add_argument("--segment", help="Optional segment, such as B2B SaaS.")
    parser.add_argument("--notes", help="Optional public or user-provided context.")
    parser.add_argument("--batch", help="Path to a JSONL batch file.")
    parser.add_argument("--run-evals", action="store_true", help="Run local evals and append eval results.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for output JSONL, traces, and briefs.")
    parser.add_argument(
        "--prompt-version",
        choices=["baseline", "improved", "rubric_scored"],
        default="improved",
        help="Prompt variant to use for model-backed steps.",
    )
    parser.add_argument("--print-full", action="store_true", help="Print the full Markdown brief after saving it.")
    return parser


def print_config_summary(config: AppConfig) -> None:
    safe_print("Configuration:")
    for key, value in config.safe_status().items():
        safe_print(f"- {key}: {value}")
    safe_print("")


def print_single_summary(result: AgentRunResult) -> None:
    output = result.output
    safe_print(f"Account research complete: {output.company_name}")
    safe_print(f"ICP Fit: {output.icp_fit_label} - {output.icp_fit_score}/100")
    safe_print(f"Confidence: {output.confidence_score:.2f}")
    safe_print(f"Markdown brief: {result.markdown_path}")
    safe_print(f"JSON output: {result.jsonl_path}")
    safe_print(f"Trace ID: {output.trace_id}")
    safe_print(f"Trace log: {result.trace_path}")
    if result.eval_results_path:
        safe_print(f"Eval results: {result.eval_results_path}")


def run_single(args: argparse.Namespace, config: AppConfig) -> int:
    if not args.company:
        raise SystemExit("--company is required unless --batch is provided.")

    account = AccountInput(
        company_name=args.company,
        company_website=args.website,
        segment=args.segment,
        user_notes=args.notes,
    )
    result = run_account_research(
        account,
        config=config,
        prompt_version=args.prompt_version,
        should_run_evals=args.run_evals,
    )
    print_single_summary(result)

    if args.print_full:
        safe_print("")
        safe_print(result.markdown_path.read_text(encoding="utf-8"))

    return 0


def run_batch(args: argparse.Namespace, config: AppConfig) -> int:
    batch_path = Path(args.batch)
    rows = read_jsonl(batch_path)
    succeeded = 0
    failed = 0

    for row in rows:
        try:
            account = AccountInput(
                company_name=row["company_name"],
                company_website=row.get("company_website"),
                segment=row.get("segment"),
                user_notes=row.get("user_notes"),
            )
            run_account_research(
                account,
                config=config,
                prompt_version=args.prompt_version,
                should_run_evals=args.run_evals,
                expected=row,
            )
            succeeded += 1
        except Exception as exc:
            failed += 1
            safe_print(f"Failed account row: {row.get('company_name', '<unknown>')} - {safe_error_message(exc)}")

    safe_print(f"Batch complete: {batch_path}")
    safe_print(f"Accounts processed: {len(rows)}")
    safe_print(f"Succeeded: {succeeded}")
    safe_print(f"Failed: {failed}")
    safe_print(f"Output directory: {config.output_dir}")
    safe_print(f"JSON output: {config.agent_runs_path}")
    if args.run_evals:
        safe_print(f"Eval results: {config.eval_results_path}")
    safe_print(f"Account briefs: {config.account_briefs_dir}")
    safe_print(f"Trace log: {config.trace_log_path}")
    return 0 if failed == 0 else 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        config = AppConfig.from_env(output_dir=args.output_dir)
        print_config_summary(config)
        arize_status = setup_arize_tracing(config)
        if arize_status.warning:
            safe_print(f"Warning: {arize_status.warning}")
            safe_print("")

        if args.batch:
            return run_batch(args, config)
        return run_single(args, config)
    except Exception as exc:
        safe_print(f"Run failed: {safe_error_message(exc)}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
