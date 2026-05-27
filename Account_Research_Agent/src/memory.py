from __future__ import annotations

import json
from pathlib import Path

from src.models import AccountResearchOutput, EvalResult
from src.utils import ensure_directory, model_to_dict, read_jsonl, safe_company_slug, sanitize_for_logging, write_jsonl


def load_icp_rubric(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_sample_accounts(path: str | Path) -> list[dict]:
    return read_jsonl(path)


def save_json_output(output: AccountResearchOutput, path: str | Path) -> Path:
    output_dict = sanitize_for_logging(model_to_dict(output))
    write_jsonl(path, output_dict)
    return Path(path)


def save_eval_results(results: list[EvalResult], path: str | Path) -> Path:
    for result in results:
        write_jsonl(path, model_to_dict(result))
    return Path(path)


def render_markdown_brief(output: AccountResearchOutput) -> str:
    safe = sanitize_for_logging(model_to_dict(output))

    def bullet_list(items: list[str]) -> str:
        if not items:
            return "- None identified.\n"
        return "\n".join(f"- {item}" for item in items) + "\n"

    signals = "\n".join(
        f"- **{signal['signal']}**: {signal['evidence']} (relevance: {signal['relevance']:.2f})"
        for signal in safe["key_business_signals"]
    ) or "- None identified."

    pain_points = "\n".join(
        f"- **{item['pain_point']}**: {item['rationale']} Evidence: {item['evidence']} "
        f"(confidence: {item['confidence']:.2f})"
        for item in safe["pain_point_hypotheses"]
    ) or "- None identified."

    criterion_scores = safe.get("icp_criterion_scores") or []
    criterion_scores_section = ""
    if criterion_scores:
        criterion_rows = "\n".join(
            f"- **{item['criterion']}** ({item['weight']} pts): {item['score']:.0f}/{item['weight']}. "
            f"{item['rationale']} Evidence: {item['evidence']}"
            for item in criterion_scores
        )
        criterion_scores_section = f"""
## ICP Criterion Scores
{criterion_rows}
"""

    sources = "\n".join(
        f"- {source['title']} ({source['source_type']}): {source.get('url') or 'no URL'}"
        for source in safe["sources"]
    ) or "- None available."

    return f"""# Account Research Brief: {safe['company_name']}

## ICP Fit
- Fit label: {safe['icp_fit_label']}
- Fit score: {safe['icp_fit_score']}/100
- Confidence score: {safe['confidence_score']:.2f}
- Evidence quality: {safe['evidence_quality']}

## Company Summary
{safe['concise_company_summary']}

## Key Business Signals
{signals}

## ICP Fit Rationale
{safe['icp_fit_rationale']}
{criterion_scores_section}

## Pain-Point Hypotheses
{pain_points}

## Recommended Outreach Angle
{safe['recommended_outreach_angle']}

## Recommended Next Action
{safe['recommended_next_action']}

## Assumptions
{bullet_list(safe['assumptions'])}
## Risks or Unknowns
{bullet_list(safe['risks_or_unknowns'])}
## Sources
{sources}

## Trace ID
{safe['trace_id']}
"""


def save_markdown_brief(output: AccountResearchOutput, account_briefs_dir: str | Path) -> Path:
    ensure_directory(account_briefs_dir)
    slug = safe_company_slug(output.company_name)
    path = Path(account_briefs_dir) / f"{slug}.md"
    path.write_text(render_markdown_brief(output), encoding="utf-8")
    return path
