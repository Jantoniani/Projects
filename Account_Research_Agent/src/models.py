from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AccountInput(BaseModel):
    company_name: str
    company_website: str | None = None
    segment: str | None = None
    user_notes: str | None = None


class Source(BaseModel):
    title: str
    url: str | None = None
    snippet: str
    source_type: str = "web"
    retrieved_at: str


class BusinessSignal(BaseModel):
    signal: str
    evidence: str
    source_url: str | None = None
    relevance: float = Field(ge=0, le=1)


class PainPointHypothesis(BaseModel):
    pain_point: str
    rationale: str
    evidence: str
    confidence: float = Field(ge=0, le=1)


class IcpCriterionScore(BaseModel):
    criterion: str
    weight: int
    score: float = Field(ge=0, le=100)
    rationale: str
    evidence: str


class AccountResearchOutput(BaseModel):
    company_name: str
    company_website: str | None = None
    segment: str | None = None
    concise_company_summary: str
    key_business_signals: list[BusinessSignal]
    icp_fit_score: int = Field(ge=0, le=100)
    icp_fit_label: Literal["High", "Medium", "Low"]
    icp_fit_rationale: str
    icp_criterion_scores: list[IcpCriterionScore] | None = None
    pain_point_hypotheses: list[PainPointHypothesis]
    recommended_outreach_angle: str
    recommended_next_action: str
    confidence_score: float = Field(ge=0, le=1)
    evidence_quality: Literal["High", "Medium", "Low"]
    assumptions: list[str]
    risks_or_unknowns: list[str]
    sources: list[Source]
    trace_id: str


class EvalResult(BaseModel):
    eval_name: str
    score: float = Field(ge=0, le=1)
    label: str
    explanation: str
    trace_id: str
    company_name: str


class TraceEvent(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    span_name: str
    start_time: str
    end_time: str
    duration_ms: float
    inputs_summary: Any | None = None
    outputs_summary: Any | None = None
    error: Any | None = None
