from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any


@dataclass(slots=True)
class Paper:
    id: str
    source: str
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    published_date: date | None = None
    url: str = ""
    pdf_url: str | None = None
    topics: list[str] = field(default_factory=list)
    recency_score: float = 0.0
    relevance_score: float = 0.0
    novelty_score: float = 0.0
    significance_score: float = 0.0
    total_score: float = 0.0
    summary: str = ""
    why_it_matters: str = ""
    classification: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    rejection_reason: str | None = None

    def canonical_key(self) -> str:
        doi = str(self.metadata.get("doi", "")).strip().lower()
        if doi:
            return f"doi:{doi}"

        normalized_title = " ".join(self.title.lower().split())
        if normalized_title:
            return normalized_title

        return self.id.lower()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "title": self.title,
            "abstract": self.abstract,
            "authors": list(self.authors),
            "published_date": self.published_date.isoformat() if self.published_date else None,
            "url": self.url,
            "pdf_url": self.pdf_url,
            "topics": list(self.topics),
            "recency_score": self.recency_score,
            "relevance_score": self.relevance_score,
            "novelty_score": self.novelty_score,
            "significance_score": self.significance_score,
            "total_score": self.total_score,
            "summary": self.summary,
            "why_it_matters": self.why_it_matters,
            "classification": self.classification,
            "metadata": dict(self.metadata),
            "rejection_reason": self.rejection_reason,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Paper":
        published_raw = payload.get("published_date")
        published_date = (
            date.fromisoformat(published_raw)
            if isinstance(published_raw, str) and published_raw
            else None
        )
        return cls(
            id=str(payload.get("id", "")).strip(),
            source=str(payload.get("source", "")).strip(),
            title=str(payload.get("title", "")).strip(),
            abstract=str(payload.get("abstract", "")).strip(),
            authors=[str(author).strip() for author in payload.get("authors", []) if str(author).strip()],
            published_date=published_date,
            url=str(payload.get("url", "")).strip(),
            pdf_url=str(payload.get("pdf_url")).strip() if payload.get("pdf_url") else None,
            topics=[str(topic).strip() for topic in payload.get("topics", []) if str(topic).strip()],
            recency_score=float(payload.get("recency_score", 0.0) or 0.0),
            relevance_score=float(payload.get("relevance_score", 0.0) or 0.0),
            novelty_score=float(payload.get("novelty_score", 0.0) or 0.0),
            significance_score=float(payload.get("significance_score", 0.0) or 0.0),
            total_score=float(payload.get("total_score", 0.0) or 0.0),
            summary=str(payload.get("summary", "")).strip(),
            why_it_matters=str(payload.get("why_it_matters", "")).strip(),
            classification=str(payload.get("classification", "")).strip(),
            metadata=dict(payload.get("metadata", {}) or {}),
            rejection_reason=(
                str(payload.get("rejection_reason")).strip()
                if payload.get("rejection_reason")
                else None
            ),
        )


@dataclass(slots=True)
class DigestReport:
    title: str
    run_timestamp: str
    topic: str
    lookback_days: int
    sources_searched: list[str]
    retrieved_count: int
    selected_count: int
    papers: list[Paper]
    planner_notes: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "run_timestamp": self.run_timestamp,
            "topic": self.topic,
            "lookback_days": self.lookback_days,
            "sources_searched": list(self.sources_searched),
            "retrieved_count": self.retrieved_count,
            "selected_count": self.selected_count,
            "planner_notes": list(self.planner_notes),
            "metadata": dict(self.metadata),
            "papers": [paper.to_dict() for paper in self.papers],
        }

