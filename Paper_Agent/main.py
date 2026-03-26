from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from ai_research_agent.agent.environment import build_environment
from ai_research_agent.agent.runner import AgentRunner, RunRequest
from config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI research paper digest agent")
    parser.add_argument("--topic", default=None, help="Topic or query to search for.")
    parser.add_argument("--days", type=int, default=None, help="Lookback window in days.")
    parser.add_argument("--max-results", type=int, default=None, help="Maximum number of papers to include.")
    parser.add_argument(
        "--output",
        choices=("markdown", "json"),
        default="markdown",
        help="Output report format.",
    )
    parser.add_argument("--save", default=None, help="Explicit output file path.")
    parser.add_argument(
        "--include-seen",
        action="store_true",
        help="Allow papers already surfaced in previous runs.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass memory-based exclusions and rebuild the digest from source results.",
    )
    parser.add_argument(
        "--quiet-progress",
        action="store_true",
        help="Suppress step-by-step progress output during the run.",
    )
    return parser


def emit_progress(message: str) -> None:
    print(f"[progress] {message}", file=sys.stderr, flush=True)


def main() -> int:
    config = load_config(Path(__file__).resolve().parent)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    parser = build_parser()
    arguments = parser.parse_args()
    runner = AgentRunner(build_environment(config))
    request = RunRequest(
        topic=arguments.topic or config.default_topic,
        days=arguments.days or config.default_days,
        max_results=arguments.max_results or config.default_max_results,
        output_format=arguments.output,
        save_path=arguments.save,
        include_seen=arguments.include_seen,
        force_refresh=arguments.force_refresh,
    )
    summary = runner.run(
        request,
        progress_callback=None if arguments.quiet_progress else emit_progress,
    )
    print("AI Research Agent completed successfully")
    print(f"Topic: {summary.topic}")
    print(f"Retrieved: {summary.retrieved_count} papers")
    print(f"Selected: {summary.selected_count} papers")
    print(f"Saved report: {summary.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
