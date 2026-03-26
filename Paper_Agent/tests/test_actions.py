from __future__ import annotations

from datetime import date, datetime, timezone

from ai_research_agent.agent.actions import (
    dedupe_papers,
    filter_recent_papers,
    normalize_papers,
    score_papers,
)
from ai_research_agent.models.paper import Paper
from config import ScoringWeights


def test_normalize_papers_from_mapping() -> None:
    normalized = normalize_papers(
        [
            {
                "id": "",
                "source": "arXiv",
                "title": "  Test   Paper ",
                "abstract": " A   machine learning paper. ",
                "authors": [" Alice ", "", "Bob"],
                "topics": [" LLM Agents ", ""],
            }
        ]
    )

    paper = normalized[0]
    assert paper.id.startswith("arxiv::")
    assert paper.title == "Test Paper"
    assert paper.abstract == "A machine learning paper."
    assert paper.authors == ["Alice", "Bob"]
    assert paper.topics == ["LLM Agents"]


def test_dedupe_papers_keeps_richer_record() -> None:
    base_date = date(2026, 3, 21)
    paper_one = Paper(
        id="arxiv:1",
        source="arXiv",
        title="Shared Title",
        abstract="Short abstract.",
        authors=["Alice"],
        published_date=base_date,
        url="https://example.org/1",
    )
    paper_two = Paper(
        id="openalex:2",
        source="OpenAlex",
        title="Shared Title",
        abstract="Longer abstract with more helpful details for ranking and summarization.",
        authors=["Alice", "Bob"],
        published_date=base_date,
        url="https://example.org/2",
        pdf_url="https://example.org/2.pdf",
    )

    unique, duplicates = dedupe_papers([paper_one, paper_two])

    assert len(unique) == 1
    assert unique[0].id == "openalex:2"
    assert len(duplicates) == 1
    assert duplicates[0].id == "arxiv:1"


def test_score_papers_prefers_recent_relevant_work() -> None:
    now = datetime(2026, 3, 22, tzinfo=timezone.utc)
    recent_relevant = Paper(
        id="p1",
        source="arXiv",
        title="Reasoning agents for machine learning workflows",
        abstract="This paper introduces a novel reasoning agent for machine learning planning.",
        authors=["Author A"],
        published_date=date(2026, 3, 21),
        url="https://example.org/p1",
    )
    older_generic = Paper(
        id="p2",
        source="OpenAlex",
        title="A study of optimization",
        abstract="General optimization analysis without a clear AI focus.",
        authors=["Author B"],
        published_date=date(2026, 2, 25),
        url="https://example.org/p2",
    )

    ranked = score_papers(
        [recent_relevant, older_generic],
        topic="LLM agents",
        weights=ScoringWeights(),
        now=now,
    )

    assert ranked[0].id == "p1"
    assert ranked[0].total_score > ranked[1].total_score


def test_filter_recent_papers_rejects_future_dates() -> None:
    now = datetime(2026, 3, 22, tzinfo=timezone.utc)
    future_paper = Paper(
        id="future",
        source="OpenAlex",
        title="Future dated agent paper",
        abstract="A future paper about agentic AI.",
        authors=["Author C"],
        published_date=date(2026, 8, 10),
        url="https://example.org/future",
    )

    kept, rejected = filter_recent_papers([future_paper], days=7, now=now)

    assert kept == []
    assert len(rejected) == 1
    assert "future" in (rejected[0].rejection_reason or "").lower()
