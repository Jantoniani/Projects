from __future__ import annotations

import json
from typing import Any

from src.models import AccountInput, BusinessSignal, Source
from src.utils import model_to_dict


BASELINE_SYSTEM_PROMPT = """You are a GTM account research assistant for an AI observability platform.
Use the provided ICP rubric, company context, and user notes. Return concise JSON only.
Do not invent facts. Mark assumptions clearly. Avoid personal contact data and spammy outreach."""


IMPROVED_SYSTEM_PROMPT = """You are a careful GTM account research assistant for an AI observability and evaluation platform.
Use only evidence from the provided sources and user notes. Separate known facts from assumptions.
Do not fabricate revenue, customers, funding, partnerships, internal initiatives, or personal data.
Ground important claims in source snippets where possible. Penalize weak evidence with lower confidence.
Return concise JSON only and include risks or unknowns when evidence is incomplete."""


RUBRIC_SCORED_SYSTEM_PROMPT = """You are a careful GTM account research assistant for an AI observability and evaluation platform.
Use only evidence from the provided sources and user notes. Separate known facts from assumptions.
Do not fabricate revenue, customers, funding, partnerships, internal initiatives, or personal data.
Ground important claims in source snippets where possible. Penalize weak evidence with lower confidence.
Before producing a final ICP fit score and label, explicitly score each ICP rubric criterion.
Each criterion score must be a weighted contribution to the final 0-100 score, not a 1-5 rating.
The criterion scores must sum to the final icp_fit_score. Explain each criterion with rationale and evidence.
Return concise JSON only and include risks or unknowns when evidence is incomplete."""


def system_prompt(prompt_version: str) -> str:
    if prompt_version == "baseline":
        return BASELINE_SYSTEM_PROMPT
    if prompt_version == "rubric_scored":
        return RUBRIC_SCORED_SYSTEM_PROMPT
    return IMPROVED_SYSTEM_PROMPT


def is_rubric_scored_prompt(prompt_version: str) -> bool:
    return prompt_version == "rubric_scored"


def _compact_sources(sources: list[Source], max_sources: int = 5) -> list[dict[str, Any]]:
    compacted: list[dict[str, Any]] = []
    for source in sources[:max_sources]:
        snippet = source.snippet[:700]
        compacted.append(
            {
                "title": source.title,
                "url": source.url,
                "snippet": snippet,
                "source_type": source.source_type,
            }
        )
    return compacted


def build_signal_extraction_prompt(account: AccountInput, sources: list[Source], rubric: dict[str, Any]) -> str:
    payload = {
        "task": "Extract business signals relevant to ICP scoring.",
        "account": model_to_dict(account),
        "icp_criteria": rubric.get("criteria", []),
        "sources": _compact_sources(sources),
        "output_schema": {
            "signals": [
                {
                    "signal": "short signal name",
                    "evidence": "short supporting evidence from sources or notes",
                    "source_url": "source URL if available, otherwise null",
                    "relevance": "number from 0 to 1",
                }
            ]
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def build_pain_points_prompt(
    account: AccountInput,
    signals: list[BusinessSignal],
    sources: list[Source],
) -> str:
    payload = {
        "task": "Generate likely pain-point hypotheses for a GTM user to review.",
        "rules": [
            "Hypotheses must be grounded in the provided signals and source snippets.",
            "Do not claim certainty.",
            "Prefer quality, eval, tracing, monitoring, reliability, experimentation, and governance pains when supported.",
        ],
        "account": model_to_dict(account),
        "signals": [model_to_dict(signal) for signal in signals],
        "sources": _compact_sources(sources),
        "output_schema": {
            "pain_point_hypotheses": [
                {
                    "pain_point": "specific likely pain",
                    "rationale": "why it may matter",
                    "evidence": "supporting signal/source",
                    "confidence": "number from 0 to 1",
                }
            ]
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def build_outreach_prompt(
    account: AccountInput,
    icp_fit_label: str,
    icp_fit_score: int,
    signals: list[BusinessSignal],
    pain_points: list[dict[str, Any]],
) -> str:
    payload = {
        "task": "Recommend a respectful outreach angle and next-best action.",
        "rules": [
            "Decision-support only; do not automate sales action.",
            "Avoid manipulative or spammy language.",
            "If evidence is weak, recommend discovery or nurture rather than a hard pitch.",
        ],
        "account": model_to_dict(account),
        "icp_fit_label": icp_fit_label,
        "icp_fit_score": icp_fit_score,
        "signals": [model_to_dict(signal) for signal in signals],
        "pain_point_hypotheses": pain_points,
        "output_schema": {
            "recommended_outreach_angle": "one concise paragraph",
            "recommended_next_action": "one concrete next step",
        },
    }
    return json.dumps(payload, ensure_ascii=False)


def build_rubric_scoring_prompt(
    account: AccountInput,
    sources: list[Source],
    signals: list[BusinessSignal],
    rubric: dict[str, Any],
) -> str:
    payload = {
        "task": "Score ICP fit by explicitly scoring every rubric criterion before final score and label.",
        "rules": [
            "Use only the provided sources, user notes, and extracted business signals.",
            "Each criterion score is the weighted contribution to the final score out of 100.",
            "Criterion scores must sum to the final icp_fit_score.",
            "If evidence is weak, assign a lower score and explain the unknown.",
            "Use labels High=75-100, Medium=45-74, Low=0-44.",
        ],
        "account": model_to_dict(account),
        "icp_criteria": rubric.get("criteria", []),
        "signals": [model_to_dict(signal) for signal in signals],
        "sources": _compact_sources(sources),
        "output_schema": {
            "icp_criterion_scores": [
                {
                    "criterion": "criterion name",
                    "weight": "criterion weight as integer",
                    "score": "weighted contribution from 0 to criterion weight",
                    "rationale": "brief rubric-specific rationale",
                    "evidence": "supporting source or user-note evidence",
                }
            ],
            "icp_fit_score": "integer from 0 to 100 equal to rounded sum of criterion scores",
            "icp_fit_label": "High, Medium, or Low",
            "icp_fit_rationale": "brief summary referencing the rubric criteria",
        },
    }
    return json.dumps(payload, ensure_ascii=False)
