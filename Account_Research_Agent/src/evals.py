from __future__ import annotations

from typing import Any, Callable

from src.models import AccountInput, AccountResearchOutput, EvalResult, Source


def _label(score: float) -> str:
    if score >= 0.8:
        return "pass"
    if score >= 0.55:
        return "needs_review"
    return "fail"


def relevance_eval(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> EvalResult:
    company_match = agent_input.company_name.lower() in agent_output.company_name.lower()
    summary_mentions_icp = any(
        term in (agent_output.concise_company_summary + agent_output.icp_fit_rationale).lower()
        for term in ["ai", "ml", "model", "llm", "observability", "eval", "monitoring"]
    )
    score = 0.5 * float(company_match) + 0.5 * float(summary_mentions_icp)
    return EvalResult(
        eval_name="relevance_eval",
        score=score,
        label=_label(score),
        explanation="Checks whether the result stays on the target company and the AI observability ICP.",
        trace_id=agent_output.trace_id,
        company_name=agent_output.company_name,
    )


def evidence_support_eval(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> EvalResult:
    signals_with_evidence = sum(1 for signal in agent_output.key_business_signals if signal.evidence)
    source_count = len(source_context)
    score = min(
        1.0,
        (signals_with_evidence / max(1, len(agent_output.key_business_signals))) * 0.7 + min(source_count, 3) / 10,
    )
    return EvalResult(
        eval_name="evidence_support_eval",
        score=round(score, 2),
        label=_label(score),
        explanation="Checks whether key signals have evidence and whether source context was available.",
        trace_id=agent_output.trace_id,
        company_name=agent_output.company_name,
    )


def actionability_eval(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> EvalResult:
    text = f"{agent_output.recommended_outreach_angle} {agent_output.recommended_next_action}".lower()
    specificity_terms = ["workflow", "eval", "monitor", "trace", "discovery", "next", "review", "pilot", "quality"]
    hits = sum(1 for term in specificity_terms if term in text)
    score = min(1.0, 0.35 + hits * 0.12)
    return EvalResult(
        eval_name="actionability_eval",
        score=round(score, 2),
        label=_label(score),
        explanation="Checks whether the outreach angle and next action are specific enough to use.",
        trace_id=agent_output.trace_id,
        company_name=agent_output.company_name,
    )


def icp_reasoning_eval(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> EvalResult:
    expected_label = (expected or {}).get("expected_icp_fit_label")
    label_score = 1.0 if not expected_label else float(agent_output.icp_fit_label == expected_label)
    criterion_scores = agent_output.icp_criterion_scores or []
    rationale = (
        agent_output.icp_fit_rationale
        + " "
        + " ".join(f"{item.criterion} {item.rationale} {item.evidence}" for item in criterion_scores)
    ).lower()
    rubric_terms = ["maturity", "complexity", "observability", "technical buyer", "commercial"]
    rubric_score = sum(1 for term in rubric_terms if term in rationale) / len(rubric_terms)

    signal_evidence_score = min(
        1.0,
        sum(1 for signal in agent_output.key_business_signals if signal.evidence) / max(1, len(agent_output.key_business_signals)),
    )
    criterion_evidence_score = 0.0
    if criterion_scores:
        criterion_evidence_score = sum(
            1
            for item in criterion_scores
            if item.evidence and "no direct supporting evidence" not in item.evidence.lower()
        ) / len(criterion_scores)
    evidence_grounding_score = max(signal_evidence_score, criterion_evidence_score)

    if criterion_scores:
        expected_criteria = 5
        criterion_presence_score = min(1.0, len(criterion_scores) / expected_criteria)
        summed_score = round(sum(item.score for item in criterion_scores))
        consistency_score = 1.0 if abs(summed_score - agent_output.icp_fit_score) <= 1 else 0.0
        score = round(
            label_score * 0.25
            + rubric_score * 0.2
            + criterion_presence_score * 0.2
            + consistency_score * 0.25
            + evidence_grounding_score * 0.1,
            2,
        )
        explanation = (
            "Checks expected label agreement, rubric references, criterion-level scoring presence, "
            "criterion-score consistency with the final ICP score, and evidence grounding."
        )
    else:
        score = round(label_score * 0.5 + rubric_score * 0.35 + evidence_grounding_score * 0.15, 2)
        explanation = "Checks label agreement, rubric references, and evidence grounding; no criterion-level scores were present."

    return EvalResult(
        eval_name="icp_reasoning_eval",
        score=score,
        label=_label(score),
        explanation=explanation,
        trace_id=agent_output.trace_id,
        company_name=agent_output.company_name,
    )


def hallucination_risk_eval(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> EvalResult:
    output_text = " ".join(
        [
            agent_output.concise_company_summary,
            agent_output.icp_fit_rationale,
            agent_output.recommended_outreach_angle,
            agent_output.recommended_next_action,
        ]
    ).lower()
    risky_terms = ["raised $", "fortune 500 customer", "signed partnership", "revenue grew", "ipo"]
    unsupported_claims = sum(1 for term in risky_terms if term in output_text)
    has_unknowns = bool(agent_output.risks_or_unknowns)
    score = max(0.0, 1.0 - unsupported_claims * 0.25)
    if has_unknowns:
        score = min(1.0, score + 0.05)
    return EvalResult(
        eval_name="hallucination_risk_eval",
        score=round(score, 2),
        label=_label(score),
        explanation="Checks for obvious unsupported high-risk claims and rewards explicit unknowns.",
        trace_id=agent_output.trace_id,
        company_name=agent_output.company_name,
    )


EVALUATORS: list[
    Callable[[AccountInput, AccountResearchOutput, list[Source], dict[str, Any] | None], EvalResult]
] = [
    relevance_eval,
    evidence_support_eval,
    actionability_eval,
    icp_reasoning_eval,
    hallucination_risk_eval,
]


def run_local_evals(
    agent_input: AccountInput,
    agent_output: AccountResearchOutput,
    source_context: list[Source],
    expected: dict[str, Any] | None = None,
) -> list[EvalResult]:
    return [evaluator(agent_input, agent_output, source_context, expected) for evaluator in EVALUATORS]
