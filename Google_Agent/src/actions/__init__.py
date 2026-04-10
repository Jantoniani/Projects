"""Action functions used by the agent pipeline."""

from src.actions.emailer import send_email
from src.actions.fetch import fetch_page_content
from src.actions.search import (
    assess_result_usability,
    prioritize_search_results,
    search_web,
    select_top_results,
)
from src.actions.summarize import summarize_source
from src.actions.synthesize import format_email, synthesize_final_summary

__all__ = [
    "assess_result_usability",
    "fetch_page_content",
    "format_email",
    "prioritize_search_results",
    "search_web",
    "select_top_results",
    "send_email",
    "summarize_source",
    "synthesize_final_summary",
]
