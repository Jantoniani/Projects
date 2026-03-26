from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    publisher: str = ""
    position: int | None = None
    date: str | None = None


class SourceDocument(BaseModel):
    number: int
    title: str
    url: str
    publisher: str = ""
    snippet: str = ""
    excerpt: str = ""


class DigestHighlight(BaseModel):
    headline: str = Field(description="Short headline for the development.")
    summary: str = Field(description="Two to three sentence explanation of the update.")
    source_numbers: list[int] = Field(
        description="Source numbers that support this highlight."
    )


class DigestDraft(BaseModel):
    subject: str = Field(description="Email subject line.")
    intro: str = Field(description="Short intro paragraph for the digest.")
    highlights: list[DigestHighlight] = Field(
        description="Top developments derived from the source set."
    )


class EmailPayload(BaseModel):
    subject: str
    text_body: str
    html_body: str


class EmailDispatchResult(BaseModel):
    delivered: bool
    dry_run: bool
    recipient: str | None


class AgentState(TypedDict, total=False):
    run_id: str
    triggered_at: str
    trigger_source: str
    query: str
    max_results: int
    recipient: str | None
    dry_run: bool
    game: dict[str, Any]
    search_results: list[SearchResult]
    source_documents: list[SourceDocument]
    digest_draft: DigestDraft
    email_payload: EmailPayload
    email_result: EmailDispatchResult
