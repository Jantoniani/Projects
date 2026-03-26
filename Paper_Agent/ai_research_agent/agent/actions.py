from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from ai_research_agent.agent.memory import MemoryManager, PersistentMemorySnapshot, WorkingMemory
from ai_research_agent.integrations.arxiv_client import ArxivClient
from ai_research_agent.integrations.llm_client import LLMClient
from ai_research_agent.integrations.openalex_client import OpenAlexClient
from ai_research_agent.models.paper import DigestReport, Paper
from ai_research_agent.output.file_writer import FileWriter
from ai_research_agent.output.json_writer import JSONWriter
from ai_research_agent.output.markdown_writer import MarkdownWriter
from config import ScoringWeights

AI_KEYWORDS = (
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "language model",
    "transformer",
    "reasoning",
    "agent",
    "multimodal",
    "reinforcement learning",
    "computer vision",
)

NOVELTY_KEYWORDS = ("novel", "first", "state-of-the-art", "improved", "new", "introduce", "propose")
SIGNIFICANCE_KEYWORDS = (
    "benchmark",
    "reasoning",
    "agent",
    "multimodal",
    "efficient",
    "safety",
    "alignment",
    "evaluation",
)
STOP_WORDS = {"the", "and", "for", "with", "that", "from", "into", "latest", "about", "advancements"}


def search_arxiv(client: ArxivClient, query: str, days: int, max_results: int) -> list[Paper]:
    return client.search(query=query, days=days, max_results=max_results)


def search_openalex(client: OpenAlexClient, query: str, days: int, max_results: int) -> list[Paper]:
    return client.search(query=query, days=days, max_results=max_results)


def normalize_papers(raw_papers: Sequence[Paper | Mapping[str, object]]) -> list[Paper]:
    normalized: list[Paper] = []
    for raw_paper in raw_papers:
        paper = raw_paper if isinstance(raw_paper, Paper) else Paper.from_dict(dict(raw_paper))
        paper.id = paper.id or _fallback_paper_id(paper)
        paper.title = " ".join(paper.title.split())
        paper.abstract = " ".join(paper.abstract.split())
        paper.authors = [author.strip() for author in paper.authors if author.strip()]
        paper.topics = [topic.strip() for topic in paper.topics if topic.strip()]
        normalized.append(paper)
    return normalized


def dedupe_papers(papers: Sequence[Paper]) -> tuple[list[Paper], list[Paper]]:
    unique_by_key: dict[str, Paper] = {}
    duplicates: list[Paper] = []
    for paper in papers:
        key = paper.canonical_key()
        existing = unique_by_key.get(key)
        if existing is None:
            unique_by_key[key] = paper
            continue

        if _paper_quality_score(paper) > _paper_quality_score(existing):
            existing.rejection_reason = f"Duplicate of {paper.id}"
            duplicates.append(existing)
            unique_by_key[key] = paper
        else:
            paper.rejection_reason = f"Duplicate of {existing.id}"
            duplicates.append(paper)

    unique_papers = sorted(
        unique_by_key.values(),
        key=lambda paper: paper.published_date or datetime(1970, 1, 1, tzinfo=timezone.utc).date(),
        reverse=True,
    )
    return unique_papers, duplicates


def filter_recent_papers(
    papers: Sequence[Paper],
    days: int,
    now: datetime | None = None,
) -> tuple[list[Paper], list[Paper]]:
    current_time = now or datetime.now(timezone.utc)
    current_date = current_time.date()
    cutoff = current_date.toordinal() - days
    kept: list[Paper] = []
    rejected: list[Paper] = []
    for paper in papers:
        if paper.published_date is None:
            paper.rejection_reason = "Missing publication date."
            rejected.append(paper)
            continue
        if paper.published_date > current_date:
            paper.rejection_reason = (
                f"Publication date {paper.published_date.isoformat()} is in the future "
                f"relative to the run date {current_date.isoformat()}."
            )
            rejected.append(paper)
            continue
        if paper.published_date.toordinal() < cutoff:
            paper.rejection_reason = f"Older than the {days}-day lookback window."
            rejected.append(paper)
            continue
        kept.append(paper)
    return kept, rejected


def filter_ai_relevant_papers(
    papers: Sequence[Paper],
    topic: str,
    llm_client: LLMClient | None = None,
) -> tuple[list[Paper], list[Paper]]:
    kept: list[Paper] = []
    rejected: list[Paper] = []
    for paper in papers:
        score = _heuristic_relevance_score(paper, topic)
        if llm_client is not None and 0.25 <= score <= 0.45:
            score = max(score, llm_client.assess_relevance(paper, topic))
        paper.relevance_score = score
        if score < 0.35:
            paper.rejection_reason = "Rejected as not sufficiently AI-relevant."
            rejected.append(paper)
            continue
        kept.append(paper)
    return kept, rejected


def score_papers(
    papers: Sequence[Paper],
    topic: str,
    weights: ScoringWeights,
    now: datetime | None = None,
) -> list[Paper]:
    current_time = now or datetime.now(timezone.utc)
    for paper in papers:
        paper.relevance_score = max(paper.relevance_score, _heuristic_relevance_score(paper, topic))
        paper.recency_score = _compute_recency_score(paper, current_time)
        paper.novelty_score = _compute_keyword_density_score(paper, NOVELTY_KEYWORDS, base_score=0.25)
        paper.significance_score = _compute_significance_score(paper)
        paper.total_score = round(
            weights.relevance * paper.relevance_score
            + weights.recency * paper.recency_score
            + weights.novelty * paper.novelty_score
            + weights.significance * paper.significance_score,
            3,
        )
    return sorted(papers, key=lambda paper: paper.total_score, reverse=True)


def summarize_paper(paper: Paper, topic: str, llm_client: LLMClient) -> Paper:
    summary, why_it_matters = llm_client.summarize_paper(paper, topic)
    analysis = llm_client.analyze_paper(paper, topic)
    paper.summary = summary
    paper.why_it_matters = why_it_matters
    paper.classification = analysis.classification
    paper.relevance_score = max(paper.relevance_score, analysis.relevance_score)
    paper.significance_score = max(paper.significance_score, analysis.significance_score)
    return paper


def classify_paper_topic(paper: Paper, topic: str, llm_client: LLMClient) -> Paper:
    paper.classification = llm_client.classify_paper_topic(paper, topic)
    return paper


def generate_markdown_digest(report: DigestReport, writer: MarkdownWriter) -> str:
    return writer.render(report)


def generate_json_digest(report: DigestReport, writer: JSONWriter) -> str:
    return writer.render(report)


def write_report(file_writer: FileWriter, content: str, destination: Path) -> Path:
    return file_writer.write(content=content, destination=destination)


def load_memory(memory_manager: MemoryManager) -> PersistentMemorySnapshot:
    return memory_manager.load_memory()


def save_memory(
    memory_manager: MemoryManager,
    working_memory: WorkingMemory,
    output_path: Path,
    lookback_days: int,
    query_text: str,
) -> None:
    memory_manager.save_memory(
        working_memory=working_memory,
        output_path=output_path,
        lookback_days=lookback_days,
        query_text=query_text,
    )


def _fallback_paper_id(paper: Paper) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", paper.title.lower()).strip("-")[:80]
    return f"{paper.source.lower()}::{slug or 'untitled-paper'}"


def _paper_quality_score(paper: Paper) -> int:
    return len(paper.abstract) + len(paper.authors) * 10 + (25 if paper.pdf_url else 0) + len(paper.topics) * 5


def _heuristic_relevance_score(paper: Paper, topic: str) -> float:
    text = f"{paper.title} {paper.abstract} {' '.join(paper.topics)}".lower()
    ai_hits = sum(1 for keyword in AI_KEYWORDS if keyword in text)
    ai_component = min(1.0, ai_hits / max(math.ceil(len(AI_KEYWORDS) / 2), 1))

    topic_terms = [
        term
        for term in re.split(r"[^a-z0-9]+", topic.lower())
        if len(term) > 2 and term not in STOP_WORDS
    ]
    if not topic_terms:
        return round(min(1.0, ai_component + 0.2), 3)

    overlap = sum(1 for term in set(topic_terms) if term in text)
    topic_component = overlap / max(len(set(topic_terms)), 1)
    return round(min(1.0, 0.25 + 0.45 * topic_component + 0.30 * ai_component), 3)


def _compute_recency_score(paper: Paper, now: datetime) -> float:
    if paper.published_date is None:
        return 0.0
    age_days = max(0, (now.date() - paper.published_date).days)
    return round(max(0.0, min(1.0, 1.0 - age_days / 30)), 3)


def _compute_keyword_density_score(paper: Paper, keywords: Sequence[str], base_score: float) -> float:
    text = f"{paper.title} {paper.abstract}".lower()
    hits = sum(1 for keyword in keywords if keyword in text)
    return round(min(1.0, base_score + hits * 0.12), 3)


def _compute_significance_score(paper: Paper) -> float:
    score = _compute_keyword_density_score(paper, SIGNIFICANCE_KEYWORDS, base_score=0.20)
    cited_by_count = int(paper.metadata.get("cited_by_count", 0) or 0)
    return round(min(1.0, score + min(cited_by_count, 15) * 0.015), 3)
