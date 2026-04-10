"""Typed schemas shared by the agent core, CLI, and API layers."""

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _validate_http_url(value: str) -> str:
    if not value.startswith(("http://", "https://")):
        raise ValueError("URL must use http:// or https://.")
    return value


class ParsedRequest(BaseModel):
    """Structured execution intent derived from a natural-language request."""

    original_message: str
    search_topic: str
    num_results: int = 3
    send_email: bool = True
    recipient_email: str | None = None
    summary_style: str | None = None
    notes: list[str] = Field(default_factory=list)

    @field_validator("original_message", "search_topic")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Text fields must be non-empty.")
        return value.strip()

    @field_validator("num_results")
    @classmethod
    def _validate_num_results(cls, value: int) -> int:
        if value <= 0 or value > 10:
            raise ValueError("num_results must be between 1 and 10.")
        return value

    @field_validator("recipient_email")
    @classmethod
    def _validate_optional_email(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if "@" not in value or value.startswith("@") or value.endswith("@"):
            raise ValueError("recipient_email must look like an email address.")
        return value


class SearchResult(BaseModel):
    """Normalized search result returned by an MCP search tool."""

    title: str
    url: str
    snippet: str | None = None
    raw_content: str | None = Field(default=None, exclude=True)
    rank: int

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Search result title must be non-empty.")
        return value.strip()

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_http_url(value.strip())

    @field_validator("rank")
    @classmethod
    def _validate_rank(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("rank must be >= 1.")
        return value


class PageContent(BaseModel):
    """Extracted readable content from a webpage."""

    url: str
    title: str | None = None
    extracted_text: str
    retrieval_ok: bool
    warning: str | None = None

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_http_url(value.strip())


class SourceSummary(BaseModel):
    """Grounded summary for a single source page."""

    url: str
    title: str | None = None
    summary: str
    key_points: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_http_url(value.strip())

    @field_validator("summary")
    @classmethod
    def _validate_summary(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("summary must be non-empty.")
        return value.strip()


class FinalSummary(BaseModel):
    """Final synthesized response built from individual source summaries."""

    executive_summary: str
    source_summaries: list[SourceSummary]
    cross_source_takeaway: str
    sources: list[SearchResult]

    @field_validator("executive_summary", "cross_source_takeaway")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Summary text must be non-empty.")
        return value.strip()


class EmailSendResult(BaseModel):
    """Outcome of attempting to send the summary email."""

    attempted: bool
    sent: bool
    recipient_email: str | None = None
    subject: str | None = None
    provider_message: str | None = None


class AgentEvent(BaseModel):
    """Structured progress event emitted during an agent run."""

    event_type: str
    step: str
    message: str
    progress_percent: int | None = None
    timestamp: datetime = Field(default_factory=_utc_now)
    data: dict[str, Any] | None = None

    @field_validator("event_type", "step", "message")
    @classmethod
    def _validate_non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("Event text fields must be non-empty.")
        return value.strip()

    @field_validator("progress_percent")
    @classmethod
    def _validate_progress_percent(cls, value: int | None) -> int | None:
        if value is None:
            return None
        if value < 0 or value > 100:
            raise ValueError("progress_percent must be between 0 and 100.")
        return value


class AgentRunState(BaseModel):
    """Run-scoped state/memory used by the orchestrator while executing."""

    user_message: str
    dry_run: bool = False
    parsed_request: ParsedRequest | None = None
    selected_results: list[SearchResult] = Field(default_factory=list)
    page_contents: list[PageContent] = Field(default_factory=list)
    source_summaries: list[SourceSummary] = Field(default_factory=list)
    final_summary: FinalSummary | None = None
    email_result: EmailSendResult | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    events: list[AgentEvent] = Field(default_factory=list)


class AgentRunResult(BaseModel):
    """Final JSON-serializable result returned by CLI/API consumers."""

    success: bool
    user_message: str
    parsed_request: ParsedRequest | None = None
    selected_results: list[SearchResult] = Field(default_factory=list)
    final_summary: FinalSummary | None = None
    email_result: EmailSendResult | None = None
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    artifact_paths: dict[str, str] = Field(default_factory=dict)
    events: list[AgentEvent] = Field(default_factory=list)


class RunAgentApiRequest(BaseModel):
    """Request body accepted by API endpoints."""

    user_message: str
    dry_run: bool = False

    @field_validator("user_message")
    @classmethod
    def _validate_user_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("user_message must be non-empty.")
        return value.strip()


class RunAgentApiResponse(AgentRunResult):
    """Response schema for the non-streaming API endpoint."""

    @model_validator(mode="after")
    def _validate_response(self) -> "RunAgentApiResponse":
        if self.success and self.final_summary is None:
            raise ValueError("Successful responses must include final_summary.")
        return self
