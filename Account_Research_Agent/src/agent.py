from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import AppConfig
from src.evals import run_local_evals
from src.memory import load_icp_rubric, save_eval_results, save_json_output, save_markdown_brief
from src.models import (
    AccountInput,
    AccountResearchOutput,
    BusinessSignal,
    EvalResult,
    IcpCriterionScore,
    PainPointHypothesis,
    Source,
)
from src.prompts import (
    build_rubric_scoring_prompt,
    build_outreach_prompt,
    build_pain_points_prompt,
    build_signal_extraction_prompt,
    is_rubric_scored_prompt,
    system_prompt,
)
from src.tools import call_model_json, search_company_context
from src.tracing import Tracer, create_trace_id
from src.utils import model_to_dict, safe_error_message


@dataclass
class AgentRunResult:
    output: AccountResearchOutput
    markdown_path: Path
    jsonl_path: Path
    trace_path: Path
    eval_results: list[EvalResult]
    eval_results_path: Path | None = None


KEYWORDS: dict[str, list[str]] = {
    "ai_ml_application_maturity": [
        "ai",
        "ml",
        "machine learning",
        "llm",
        "rag",
        "agent",
        "copilot",
        "model",
        "recommendation",
        "underwriting",
        "predictive",
        "clinical",
    ],
    "production_complexity": [
        "production",
        "customer-facing",
        "enterprise",
        "regulated",
        "clinical",
        "underwriting",
        "mission-critical",
        "high-volume",
        "logistics",
        "scale",
    ],
    "observability_evaluation_need": [
        "observability",
        "evaluation",
        "eval",
        "monitoring",
        "trace",
        "tracing",
        "hallucination",
        "quality",
        "reliability",
        "drift",
        "safety",
        "trust",
        "experimentation",
    ],
    "technical_buyer_presence": [
        "engineer",
        "ml engineer",
        "ai engineer",
        "data scientist",
        "platform",
        "product engineering",
        "data team",
        "technical",
    ],
    "commercial_fit": [
        "enterprise",
        "b2b",
        "platform",
        "funded",
        "series",
        "customers",
        "commercial",
        "mid-market",
        "global",
        "large",
    ],
}

CRITERION_LABELS = {
    "ai_ml_application_maturity": "AI/ML application maturity",
    "production_complexity": "Production complexity",
    "observability_evaluation_need": "Observability/evaluation need",
    "technical_buyer_presence": "Technical buyer presence",
    "commercial_fit": "Commercial fit",
}


def run_account_research(
    account_input: AccountInput,
    config: AppConfig | None = None,
    prompt_version: str = "improved",
    should_run_evals: bool = False,
    expected: dict[str, Any] | None = None,
) -> AgentRunResult:
    config = config or AppConfig.from_env()
    trace_id = create_trace_id()
    tracer = Tracer(trace_id, config.trace_log_path)

    with tracer.span(
        "agent.run",
        inputs_summary={
            "company_name": account_input.company_name,
            "has_website": bool(account_input.company_website),
            "segment": account_input.segment,
            "has_user_notes": bool(account_input.user_notes),
            "prompt_version": prompt_version,
        },
    ) as root_span:
        parent_span_id = root_span.span_id

        with tracer.span("load_icp_rubric", {"path": str(config.icp_rubric_path)}, parent_span_id) as span:
            rubric = load_icp_rubric(config.icp_rubric_path)
            span.set_outputs({"criteria_count": len(rubric.get("criteria", []))})

        with tracer.span(
            "gather_company_context",
            {"company_name": account_input.company_name, "search_provider": config.safe_status()["SEARCH_PROVIDER"]},
            parent_span_id,
        ) as span:
            sources = search_company_context(
                account_input.company_name,
                account_input.company_website,
                config=config,
                user_notes=account_input.user_notes,
            )
            span.set_outputs({"source_count": len(sources), "source_types": sorted({source.source_type for source in sources})})

        with tracer.span("extract_business_signals", {"source_count": len(sources)}, parent_span_id) as span:
            signals = extract_business_signals(account_input, sources, rubric, config, prompt_version)
            span.set_outputs({"signal_count": len(signals), "signals": [signal.signal for signal in signals]})

        with tracer.span("score_icp_fit", {"signal_count": len(signals)}, parent_span_id) as span:
            score, label, rationale, criterion_scores, criterion_score_details = score_icp_fit(
                account_input,
                sources,
                signals,
                rubric,
                config,
                prompt_version,
            )
            span.set_outputs(
                {
                    "icp_fit_score": score,
                    "icp_fit_label": label,
                    "criterion_scores": criterion_scores,
                    "has_criterion_score_details": bool(criterion_score_details),
                }
            )

        with tracer.span("generate_pain_point_hypotheses", {"icp_fit_label": label}, parent_span_id) as span:
            pain_points = generate_pain_point_hypotheses(account_input, signals, sources, config, prompt_version)
            span.set_outputs({"pain_point_count": len(pain_points)})

        with tracer.span("generate_outreach_recommendation", {"icp_fit_score": score}, parent_span_id) as span:
            outreach_angle, next_action = generate_outreach_recommendation(
                account_input,
                label,
                score,
                signals,
                pain_points,
                config,
                prompt_version,
            )
            span.set_outputs({"has_outreach_angle": bool(outreach_angle), "has_next_action": bool(next_action)})

        with tracer.span("validate_output", {"company_name": account_input.company_name}, parent_span_id) as span:
            output = validate_agent_output(
                account_input=account_input,
                sources=sources,
                signals=signals,
                score=score,
                label=label,
                rationale=rationale,
                criterion_score_details=criterion_score_details,
                pain_points=pain_points,
                outreach_angle=outreach_angle,
                next_action=next_action,
                trace_id=trace_id,
            )
            span.set_outputs({"icp_fit_label": output.icp_fit_label, "confidence_score": output.confidence_score})

        with tracer.span("save_outputs", {"output_dir": str(config.output_dir)}, parent_span_id) as span:
            jsonl_path = save_json_output(output, config.agent_runs_path)
            markdown_path = save_markdown_brief(output, config.account_briefs_dir)
            span.set_outputs({"jsonl_path": str(jsonl_path), "markdown_path": str(markdown_path)})

        eval_results: list[EvalResult] = []
        eval_results_path: Path | None = None
        if should_run_evals:
            with tracer.span("run_local_evals", {"eval_count": 5}, parent_span_id) as span:
                eval_results = run_local_evals(account_input, output, sources, expected=expected)
                eval_results_path = save_eval_results(eval_results, config.eval_results_path)
                span.set_outputs(
                    {
                        "eval_results_path": str(eval_results_path),
                        "average_score": round(sum(result.score for result in eval_results) / len(eval_results), 2),
                    }
                )

        root_span.set_outputs(
            {
                "company_name": output.company_name,
                "icp_fit_label": output.icp_fit_label,
                "icp_fit_score": output.icp_fit_score,
                "markdown_path": str(markdown_path),
                "jsonl_path": str(jsonl_path),
                "trace_path": str(config.trace_log_path),
            }
        )

    return AgentRunResult(
        output=output,
        markdown_path=markdown_path,
        jsonl_path=jsonl_path,
        trace_path=config.trace_log_path,
        eval_results=eval_results,
        eval_results_path=eval_results_path,
    )


def extract_business_signals(
    account_input: AccountInput,
    sources: list[Source],
    rubric: dict[str, Any],
    config: AppConfig,
    prompt_version: str,
) -> list[BusinessSignal]:
    messages = [
        {"role": "system", "content": system_prompt(prompt_version)},
        {"role": "user", "content": build_signal_extraction_prompt(account_input, sources, rubric)},
    ]
    try:
        model_response = call_model_json(messages, config)
        if model_response and isinstance(model_response.get("signals"), list):
            parsed = _parse_business_signals(model_response["signals"])
            if parsed:
                return parsed[:8]
    except Exception:
        pass

    return _heuristic_business_signals(account_input, sources)


def score_icp_fit(
    account_input: AccountInput,
    sources: list[Source],
    signals: list[BusinessSignal],
    rubric: dict[str, Any],
    config: AppConfig,
    prompt_version: str,
) -> tuple[int, str, str, dict[str, float], list[IcpCriterionScore] | None]:
    text = _context_text(account_input, sources, signals)
    criterion_scores: dict[str, float] = {}

    for criterion in rubric.get("criteria", []):
        key = criterion.get("key", "")
        keywords = KEYWORDS.get(key, [])
        hits = sum(1 for keyword in keywords if keyword in text)
        signal_boost = sum(signal.relevance for signal in signals if any(keyword in signal.signal.lower() for keyword in keywords))
        criterion_scores[key] = min(1.0, hits / 4 + signal_boost / 10)

    criterion_score_details: list[IcpCriterionScore] | None = None
    if is_rubric_scored_prompt(prompt_version):
        criterion_score_details = _model_rubric_scores(account_input, sources, signals, rubric, config)
        if criterion_score_details is None:
            criterion_score_details = _heuristic_criterion_score_details(rubric, criterion_scores, signals, sources)
        score = _final_score_from_criterion_details(criterion_score_details)
        label = _label_from_score(score)
        rationale = _criterion_score_rationale(score, label, criterion_score_details)
        return score, label, rationale, criterion_scores, criterion_score_details

    score = _final_score_from_normalized_criteria(rubric, criterion_scores)
    label = "High" if score >= 75 else "Medium" if score >= 45 else "Low"

    rationale_parts = []
    for criterion in rubric.get("criteria", []):
        key = criterion.get("key", "")
        label_text = CRITERION_LABELS.get(key, criterion.get("name", key))
        rationale_parts.append(f"{label_text}: {criterion_scores.get(key, 0):.2f}")

    rationale = (
        f"Rubric-based score is {score}/100 ({label}). "
        f"Criterion strengths: {'; '.join(rationale_parts)}. "
        "The score favors evidence of production AI/ML maturity, complexity, observability/evaluation pain, "
        "technical buyer presence, and commercial fit."
    )
    return score, label, rationale, criterion_scores, criterion_score_details


def _final_score_from_normalized_criteria(rubric: dict[str, Any], criterion_scores: dict[str, float]) -> int:
    weighted_score = 0.0
    total_weight = 0.0
    for criterion in rubric.get("criteria", []):
        key = criterion.get("key", "")
        weight = float(criterion.get("weight", 0))
        weighted_score += criterion_scores.get(key, 0) * weight
        total_weight += weight
    return int(round((weighted_score / max(total_weight, 1)) * 100))


def _label_from_score(score: int) -> str:
    return "High" if score >= 75 else "Medium" if score >= 45 else "Low"


def _model_rubric_scores(
    account_input: AccountInput,
    sources: list[Source],
    signals: list[BusinessSignal],
    rubric: dict[str, Any],
    config: AppConfig,
) -> list[IcpCriterionScore] | None:
    messages = [
        {"role": "system", "content": system_prompt("rubric_scored")},
        {"role": "user", "content": build_rubric_scoring_prompt(account_input, sources, signals, rubric)},
    ]
    try:
        model_response = call_model_json(messages, config)
        if model_response and isinstance(model_response.get("icp_criterion_scores"), list):
            parsed = _parse_criterion_scores(model_response["icp_criterion_scores"], rubric)
            if parsed:
                return parsed
    except Exception:
        pass
    return None


def _parse_criterion_scores(items: list[dict[str, Any]], rubric: dict[str, Any]) -> list[IcpCriterionScore]:
    expected = {criterion.get("name", ""): int(criterion.get("weight", 0)) for criterion in rubric.get("criteria", [])}
    parsed: list[IcpCriterionScore] = []

    for item in items:
        criterion_name = str(item.get("criterion", "")).strip()
        if not criterion_name:
            continue
        weight = int(item.get("weight") or expected.get(criterion_name, 0))
        score = max(0.0, min(float(item.get("score", 0)), float(weight)))
        try:
            parsed.append(
                IcpCriterionScore(
                    criterion=criterion_name,
                    weight=weight,
                    score=round(score, 2),
                    rationale=str(item.get("rationale", "")).strip(),
                    evidence=str(item.get("evidence", "")).strip(),
                )
            )
        except Exception as exc:
            safe_error_message(exc)

    expected_names = set(expected)
    parsed_names = {item.criterion for item in parsed}
    if not expected_names.issubset(parsed_names):
        return []
    return _normalize_criterion_detail_scores(parsed)


def _heuristic_criterion_score_details(
    rubric: dict[str, Any],
    criterion_scores: dict[str, float],
    signals: list[BusinessSignal],
    sources: list[Source],
) -> list[IcpCriterionScore]:
    criteria = rubric.get("criteria", [])
    raw_scores = [
        max(0.0, min(1.0, criterion_scores.get(criterion.get("key", ""), 0.0))) * float(criterion.get("weight", 0))
        for criterion in criteria
    ]
    integer_scores = _integer_scores_that_sum_to_final(raw_scores)

    details: list[IcpCriterionScore] = []
    for criterion, score in zip(criteria, integer_scores):
        key = criterion.get("key", "")
        name = criterion.get("name", CRITERION_LABELS.get(key, key))
        weight = int(criterion.get("weight", 0))
        strength = max(0.0, min(1.0, criterion_scores.get(key, 0.0)))
        evidence = _evidence_for_criterion(name, signals, sources)
        details.append(
            IcpCriterionScore(
                criterion=name,
                weight=weight,
                score=float(score),
                rationale=_criterion_detail_rationale(name, strength),
                evidence=evidence,
            )
        )
    return details


def _integer_scores_that_sum_to_final(raw_scores: list[float]) -> list[int]:
    final_score = int(round(sum(raw_scores)))
    floors = [int(score) for score in raw_scores]
    remainder = final_score - sum(floors)
    ranked = sorted(range(len(raw_scores)), key=lambda index: raw_scores[index] - floors[index], reverse=True)
    for index in ranked[:remainder]:
        floors[index] += 1
    return floors


def _normalize_criterion_detail_scores(details: list[IcpCriterionScore]) -> list[IcpCriterionScore]:
    raw_scores = [min(float(detail.weight), max(0.0, float(detail.score))) for detail in details]
    integer_scores = _integer_scores_that_sum_to_final(raw_scores)
    normalized: list[IcpCriterionScore] = []
    for detail, score in zip(details, integer_scores):
        normalized.append(detail.model_copy(update={"score": float(score)}))
    return normalized


def _final_score_from_criterion_details(details: list[IcpCriterionScore]) -> int:
    return max(0, min(100, int(round(sum(detail.score for detail in details)))))


def _criterion_score_rationale(score: int, label: str, details: list[IcpCriterionScore]) -> str:
    parts = [
        f"{detail.criterion}: {detail.score:.0f}/{detail.weight}"
        for detail in details
    ]
    return (
        f"Rubric-scored ICP fit is {score}/100 ({label}), based on explicit weighted criterion scoring. "
        f"Criterion contributions: {'; '.join(parts)}. "
        "The assessment ties each rubric criterion to evidence quality and identified business signals."
    )


def _criterion_detail_rationale(criterion_name: str, strength: float) -> str:
    if strength >= 0.8:
        level = "Strong"
    elif strength >= 0.5:
        level = "Moderate"
    elif strength > 0:
        level = "Limited"
    else:
        level = "No clear"
    return f"{level} evidence for {criterion_name.lower()} based on the available context and extracted signals."


def _evidence_for_criterion(criterion_name: str, signals: list[BusinessSignal], sources: list[Source]) -> str:
    criterion_lower = criterion_name.lower()
    for signal in signals:
        if signal.signal.lower() == criterion_lower and signal.evidence:
            return signal.evidence
    for signal in signals:
        if any(word in signal.signal.lower() for word in criterion_lower.split()) and signal.evidence:
            return signal.evidence
    return "No direct supporting evidence identified in the available sources."


def generate_pain_point_hypotheses(
    account_input: AccountInput,
    signals: list[BusinessSignal],
    sources: list[Source],
    config: AppConfig,
    prompt_version: str,
) -> list[PainPointHypothesis]:
    messages = [
        {"role": "system", "content": system_prompt(prompt_version)},
        {"role": "user", "content": build_pain_points_prompt(account_input, signals, sources)},
    ]
    try:
        model_response = call_model_json(messages, config)
        if model_response and isinstance(model_response.get("pain_point_hypotheses"), list):
            parsed = _parse_pain_points(model_response["pain_point_hypotheses"])
            if parsed:
                return parsed[:5]
    except Exception:
        pass

    return _heuristic_pain_points(account_input, signals, sources)


def generate_outreach_recommendation(
    account_input: AccountInput,
    icp_fit_label: str,
    icp_fit_score: int,
    signals: list[BusinessSignal],
    pain_points: list[PainPointHypothesis],
    config: AppConfig,
    prompt_version: str,
) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": system_prompt(prompt_version)},
        {
            "role": "user",
            "content": build_outreach_prompt(
                account_input,
                icp_fit_label,
                icp_fit_score,
                signals,
                [model_to_dict(item) for item in pain_points],
            ),
        },
    ]
    try:
        model_response = call_model_json(messages, config)
        if model_response:
            angle = str(model_response.get("recommended_outreach_angle") or "").strip()
            action = str(model_response.get("recommended_next_action") or "").strip()
            if angle and action:
                return angle, action
    except Exception:
        pass

    return _heuristic_outreach(account_input, icp_fit_label, icp_fit_score, signals, pain_points)


def validate_agent_output(
    account_input: AccountInput,
    sources: list[Source],
    signals: list[BusinessSignal],
    score: int,
    label: str,
    rationale: str,
    criterion_score_details: list[IcpCriterionScore] | None,
    pain_points: list[PainPointHypothesis],
    outreach_angle: str,
    next_action: str,
    trace_id: str,
) -> AccountResearchOutput:
    score = max(0, min(100, int(score)))
    label = "High" if score >= 75 else "Medium" if score >= 45 else "Low"
    evidence_quality = _evidence_quality(sources, signals)
    confidence_score = _confidence_score(evidence_quality, score, sources)
    summary = _company_summary(account_input, sources)

    assumptions = ["User-provided notes are treated as provided context and should be reviewed by a human."]
    if not any(source.source_type == "web_search" for source in sources):
        assumptions.append("No live web search evidence was used unless a search provider is configured.")
    if label in {"High", "Medium"}:
        assumptions.append("Pain-point hypotheses assume the identified AI/ML workflows are or will become production-relevant.")

    risks_or_unknowns = [
        "Public context may be incomplete or stale.",
        "The agent does not verify budget, active buying intent, or internal tool ownership.",
    ]
    if evidence_quality == "Low":
        risks_or_unknowns.append("Evidence quality is low; validate AI maturity before prioritizing outreach.")

    return AccountResearchOutput(
        company_name=account_input.company_name,
        company_website=account_input.company_website,
        segment=account_input.segment,
        concise_company_summary=summary,
        key_business_signals=signals[:8],
        icp_fit_score=score,
        icp_fit_label=label,
        icp_fit_rationale=rationale,
        icp_criterion_scores=criterion_score_details,
        pain_point_hypotheses=pain_points[:5],
        recommended_outreach_angle=outreach_angle,
        recommended_next_action=next_action,
        confidence_score=confidence_score,
        evidence_quality=evidence_quality,
        assumptions=assumptions,
        risks_or_unknowns=risks_or_unknowns,
        sources=sources[:8],
        trace_id=trace_id,
    )


def _parse_business_signals(items: list[dict[str, Any]]) -> list[BusinessSignal]:
    parsed: list[BusinessSignal] = []
    for item in items:
        try:
            parsed.append(
                BusinessSignal(
                    signal=str(item.get("signal", "")).strip(),
                    evidence=str(item.get("evidence", "")).strip(),
                    source_url=item.get("source_url"),
                    relevance=float(item.get("relevance", 0.5)),
                )
            )
        except Exception as exc:
            safe_error_message(exc)
    return [signal for signal in parsed if signal.signal and signal.evidence]


def _parse_pain_points(items: list[dict[str, Any]]) -> list[PainPointHypothesis]:
    parsed: list[PainPointHypothesis] = []
    for item in items:
        try:
            parsed.append(
                PainPointHypothesis(
                    pain_point=str(item.get("pain_point", "")).strip(),
                    rationale=str(item.get("rationale", "")).strip(),
                    evidence=str(item.get("evidence", "")).strip(),
                    confidence=float(item.get("confidence", 0.5)),
                )
            )
        except Exception as exc:
            safe_error_message(exc)
    return [point for point in parsed if point.pain_point and point.rationale]


def _heuristic_business_signals(account_input: AccountInput, sources: list[Source]) -> list[BusinessSignal]:
    text = _context_text(account_input, sources, [])
    signals: list[BusinessSignal] = []
    for key, keywords in KEYWORDS.items():
        matches = [keyword for keyword in keywords if keyword in text]
        if matches:
            evidence = _best_evidence_sentence(sources, matches) or f"Context contains signals related to {', '.join(matches[:3])}."
            signals.append(
                BusinessSignal(
                    signal=CRITERION_LABELS.get(key, key),
                    evidence=evidence,
                    source_url=_source_url_for_evidence(sources, evidence),
                    relevance=min(1.0, 0.45 + len(set(matches)) * 0.1),
                )
            )

    if not signals:
        signals.append(
            BusinessSignal(
                signal="Limited AI/ML fit evidence",
                evidence="Available context does not show clear production AI/ML, eval, observability, or technical buyer signals.",
                source_url=sources[0].url if sources else None,
                relevance=0.2,
            )
        )
    return signals[:8]


def _heuristic_pain_points(
    account_input: AccountInput,
    signals: list[BusinessSignal],
    sources: list[Source],
) -> list[PainPointHypothesis]:
    text = _context_text(account_input, sources, signals)
    pain_points: list[PainPointHypothesis] = []

    if any(term in text for term in ["llm", "rag", "agent", "copilot", "hallucination"]):
        pain_points.append(
            PainPointHypothesis(
                pain_point="Evaluating LLM behavior before and after prompt, model, or retrieval changes",
                rationale="LLM and agentic features can regress in subtle ways without repeatable evals and traces.",
                evidence=_first_signal_evidence(signals) or "LLM/agent signals appear in the provided context.",
                confidence=0.78,
            )
        )

    if any(term in text for term in ["clinical", "regulated", "underwriting", "fintech", "healthcare", "safety"]):
        pain_points.append(
            PainPointHypothesis(
                pain_point="Creating auditable quality checks for high-risk AI decisions",
                rationale="Regulated or high-impact workflows need evidence of model quality, monitoring, and human review.",
                evidence=_first_signal_evidence(signals) or "Regulated or high-risk workflow signals appear in the context.",
                confidence=0.74,
            )
        )

    if any(term in text for term in ["recommendation", "predictive", "drift", "logistics", "model"]):
        pain_points.append(
            PainPointHypothesis(
                pain_point="Monitoring production model drift and quality across changing real-world data",
                rationale="Predictive and recommendation systems can degrade as customer behavior, operations, or data distributions change.",
                evidence=_first_signal_evidence(signals) or "Predictive/model usage appears in the provided context.",
                confidence=0.68,
            )
        )

    if any(term in text for term in ["enterprise", "platform", "customers", "scale"]):
        pain_points.append(
            PainPointHypothesis(
                pain_point="Giving technical and GTM teams shared visibility into AI quality for enterprise deployments",
                rationale="Enterprise-facing AI products often need explainable quality signals for roadmap, support, and customer trust conversations.",
                evidence=_first_signal_evidence(signals) or "Enterprise/platform signals appear in the provided context.",
                confidence=0.66,
            )
        )

    if not pain_points:
        pain_points.append(
            PainPointHypothesis(
                pain_point="AI observability need is not yet clear",
                rationale="The available context does not show enough evidence of production AI systems to infer a strong platform pain.",
                evidence="No strong AI/ML production signals were identified.",
                confidence=0.35,
            )
        )
    return pain_points[:5]


def _heuristic_outreach(
    account_input: AccountInput,
    icp_fit_label: str,
    icp_fit_score: int,
    signals: list[BusinessSignal],
    pain_points: list[PainPointHypothesis],
) -> tuple[str, str]:
    top_pain = pain_points[0].pain_point if pain_points else "AI quality and observability"
    if icp_fit_label == "High":
        return (
            f"Lead with the likely need for repeatable AI quality workflows around {top_pain.lower()}. "
            "Position the conversation around evals, tracing, and production monitoring rather than a generic AI platform pitch.",
            "Ask a technical product or AI platform owner how they currently evaluate model or prompt changes before production release.",
        )
    if icp_fit_label == "Medium":
        return (
            f"Use a discovery-led angle: validate whether {account_input.company_name} has production AI workflows where {top_pain.lower()} is becoming painful.",
            "Review public product docs or ask a warm discovery question about who owns AI quality, monitoring, and release confidence.",
        )
    return (
        "Do not prioritize a hard outreach motion yet. The available evidence does not show a clear production AI observability need.",
        "Nurture or research further until there is clearer evidence of customer-facing AI, ML engineering ownership, or quality-monitoring pain.",
    )


def _context_text(account_input: AccountInput, sources: list[Source], signals: list[BusinessSignal]) -> str:
    parts = [
        account_input.company_name,
        account_input.company_website or "",
        account_input.segment or "",
        account_input.user_notes or "",
    ]
    parts.extend(source.snippet for source in sources)
    parts.extend(signal.signal for signal in signals)
    parts.extend(signal.evidence for signal in signals)
    return " ".join(parts).lower()


def _best_evidence_sentence(sources: list[Source], matches: list[str]) -> str | None:
    for source in sources:
        sentences = source.snippet.replace("\n", " ").split(".")
        for sentence in sentences:
            sentence_text = sentence.strip()
            lower_sentence = sentence_text.lower()
            if sentence_text and any(match in lower_sentence for match in matches):
                return sentence_text[:300]
    return None


def _source_url_for_evidence(sources: list[Source], evidence: str) -> str | None:
    evidence_lower = evidence.lower()
    for source in sources:
        if evidence_lower and evidence_lower[:60] in source.snippet.lower():
            return source.url
    return sources[0].url if sources else None


def _first_signal_evidence(signals: list[BusinessSignal]) -> str:
    for signal in signals:
        if signal.evidence:
            return signal.evidence
    return ""


def _company_summary(account_input: AccountInput, sources: list[Source]) -> str:
    source_sentence = ""
    for source in sources:
        if source.snippet:
            source_sentence = source.snippet.replace("\n", " ").split(".")[0].strip()
            break
    if source_sentence:
        return f"Based on available context, {account_input.company_name} appears to be connected to: {source_sentence}."
    return f"Limited context is available for {account_input.company_name}; additional research is needed before making a prioritization decision."


def _evidence_quality(sources: list[Source], signals: list[BusinessSignal]) -> str:
    has_web = any(source.source_type == "web_search" for source in sources)
    has_mock_or_notes = bool(sources)
    strong_signals = sum(1 for signal in signals if signal.relevance >= 0.65)
    if has_web and strong_signals >= 3:
        return "High"
    if has_mock_or_notes and strong_signals >= 2:
        return "Medium"
    return "Low"


def _confidence_score(evidence_quality: str, score: int, sources: list[Source]) -> float:
    base = {"High": 0.82, "Medium": 0.68, "Low": 0.45}[evidence_quality]
    if 40 <= score <= 55 or 70 <= score <= 80:
        base -= 0.05
    if len(sources) >= 3:
        base += 0.04
    return round(max(0.0, min(1.0, base)), 2)
