from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ai_research_agent.models.paper import Paper

try:
    from openai import OpenAI
except ImportError:  # pragma: no cover - exercised in tests by absence of SDK
    OpenAI = None  # type: ignore[assignment]

LOGGER = logging.getLogger(__name__)

DEFAULT_SUMMARIZE_PROMPT = """You are generating a cautious AI research digest entry.
Use only the supplied title, abstract, and metadata.
Return valid JSON with keys:
summary, why_it_matters, classification, relevance_score, significance_score.
Keep summary to 2-4 sentences and why_it_matters to 1-2 sentences.
If the abstract is weak or unclear, explicitly say that confidence is limited.

Topic: {topic}
Title: {title}
Authors: {authors}
Published date: {published_date}
Source: {source}
Abstract:
{abstract}
Metadata:
{metadata}
"""

DEFAULT_CLASSIFY_PROMPT = """Classify the AI paper below into a short topic label.
Use only the supplied information and return JSON with one key: classification.

Topic request: {topic}
Title: {title}
Abstract:
{abstract}
Metadata:
{metadata}
"""

FALLBACK_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "LLM Agents": ("agent", "tool use", "planning", "workflow", "autonomous"),
    "Reasoning Models": ("reasoning", "chain-of-thought", "deliberate", "math", "logic"),
    "Multimodal AI": ("multimodal", "vision-language", "audio", "image", "video"),
    "Generative Models": ("diffusion", "generation", "generative", "synthesis"),
    "Reinforcement Learning": ("reinforcement learning", "policy", "reward", "rl"),
    "Efficiency and Systems": ("efficient", "latency", "compression", "quantization", "serving"),
    "Evaluation and Safety": ("safety", "alignment", "benchmark", "evaluation", "robustness"),
}


@dataclass(frozen=True, slots=True)
class PaperAnalysis:
    summary: str
    why_it_matters: str
    classification: str
    relevance_score: float
    significance_score: float


class LLMClient:
    def __init__(self, prompts_dir: Path, api_key: str | None, model: str) -> None:
        self.prompts_dir = prompts_dir
        self.api_key = api_key
        self.model = model
        self._client = OpenAI(api_key=api_key) if api_key and OpenAI is not None else None
        self._analysis_cache: dict[tuple[str, str], PaperAnalysis] = {}
        self._summary_prompt = self._load_prompt("summarize_paper.txt", DEFAULT_SUMMARIZE_PROMPT)
        self._classify_prompt = self._load_prompt("classify_paper.txt", DEFAULT_CLASSIFY_PROMPT)

    @property
    def is_available(self) -> bool:
        return self._client is not None

    def analyze_paper(self, paper: Paper, topic: str) -> PaperAnalysis:
        cache_key = (paper.id, topic.strip().lower())
        if cache_key in self._analysis_cache:
            return self._analysis_cache[cache_key]

        fallback_analysis = self._fallback_analysis(paper, topic)
        if not self.is_available:
            self._analysis_cache[cache_key] = fallback_analysis
            return fallback_analysis

        prompt = self._summary_prompt.format(
            topic=topic,
            title=paper.title,
            authors=", ".join(paper.authors) or "Unknown",
            published_date=paper.published_date.isoformat() if paper.published_date else "Unknown",
            source=paper.source,
            abstract=paper.abstract or "No abstract provided.",
            metadata=json.dumps(paper.metadata, sort_keys=True),
        )
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise research assistant. Answer with JSON only.",
                    },
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or "{}"
            payload = json.loads(content)
            analysis = PaperAnalysis(
                summary=self._clean_sentence(payload.get("summary")) or fallback_analysis.summary,
                why_it_matters=self._clean_sentence(payload.get("why_it_matters")) or fallback_analysis.why_it_matters,
                classification=self._clean_sentence(payload.get("classification")) or fallback_analysis.classification,
                relevance_score=self._bounded_score(payload.get("relevance_score"), fallback_analysis.relevance_score),
                significance_score=self._bounded_score(
                    payload.get("significance_score"),
                    fallback_analysis.significance_score,
                ),
            )
        except Exception:  # pragma: no cover - network/API failures are not deterministic in tests
            LOGGER.exception("Falling back to deterministic LLM behavior for paper '%s'.", paper.title)
            analysis = fallback_analysis

        self._analysis_cache[cache_key] = analysis
        return analysis

    def summarize_paper(self, paper: Paper, topic: str) -> tuple[str, str]:
        analysis = self.analyze_paper(paper, topic)
        return analysis.summary, analysis.why_it_matters

    def classify_paper_topic(self, paper: Paper, topic: str) -> str:
        analysis = self.analyze_paper(paper, topic)
        if analysis.classification:
            return analysis.classification

        if not self.is_available:
            return self._fallback_classification(paper)

        prompt = self._classify_prompt.format(
            topic=topic,
            title=paper.title,
            abstract=paper.abstract or "No abstract provided.",
            metadata=json.dumps(paper.metadata, sort_keys=True),
        )
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": "Classify the paper and answer with JSON only."},
                    {"role": "user", "content": prompt},
                ],
            )
            content = response.choices[0].message.content or "{}"
            payload = json.loads(content)
            classification = self._clean_sentence(payload.get("classification"))
            return classification or self._fallback_classification(paper)
        except Exception:  # pragma: no cover
            LOGGER.exception("Falling back to deterministic classification for paper '%s'.", paper.title)
            return self._fallback_classification(paper)

    def assess_relevance(self, paper: Paper, topic: str) -> float:
        return self.analyze_paper(paper, topic).relevance_score

    def _fallback_analysis(self, paper: Paper, topic: str) -> PaperAnalysis:
        summary = self._fallback_summary(paper)
        classification = self._fallback_classification(paper)
        relevance_score = self._fallback_relevance_score(paper, topic)
        significance_score = self._fallback_significance_score(paper)
        why_it_matters = (
            f"This paper looks most relevant to {classification.lower()} and may matter because it targets "
            f"{topic or 'recent AI progress'} with recent evidence from the paper metadata."
        )
        if not paper.abstract:
            why_it_matters += " Confidence is limited because the source did not provide an abstract."

        return PaperAnalysis(
            summary=summary,
            why_it_matters=why_it_matters,
            classification=classification,
            relevance_score=relevance_score,
            significance_score=significance_score,
        )

    def _fallback_summary(self, paper: Paper) -> str:
        abstract = " ".join(paper.abstract.split())
        if not abstract:
            return (
                f"{paper.title} is a recent {paper.source} paper. The source did not expose an abstract, "
                "so this digest can only rely on the title and metadata."
            )

        sentences = [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", abstract) if segment.strip()]
        excerpt = " ".join(sentences[:2]) if sentences else abstract[:300].strip()
        if not excerpt.endswith((".", "!", "?")):
            excerpt = f"{excerpt}."
        return excerpt

    def _fallback_classification(self, paper: Paper) -> str:
        text = f"{paper.title} {paper.abstract} {' '.join(paper.topics)}".lower()
        for label, keywords in FALLBACK_TOPIC_KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                return label
        return "General AI Research"

    def _fallback_relevance_score(self, paper: Paper, topic: str) -> float:
        text = f"{paper.title} {paper.abstract} {' '.join(paper.topics)}".lower()
        ai_keywords = ("ai", "artificial intelligence", "machine learning", "neural", "language model")
        ai_hits = sum(1 for keyword in ai_keywords if keyword in text)
        topic_terms = [term for term in re.split(r"[^a-z0-9]+", topic.lower()) if len(term) > 2]
        topic_hits = sum(1 for term in set(topic_terms) if term in text)
        baseline = min(1.0, ai_hits / max(len(ai_keywords), 1) + 0.25)
        if not topic_terms:
            return round(baseline, 3)
        return round(min(1.0, baseline + topic_hits / max(len(set(topic_terms)), 1)), 3)

    def _fallback_significance_score(self, paper: Paper) -> float:
        text = f"{paper.title} {paper.abstract}".lower()
        keywords = ("benchmark", "state-of-the-art", "novel", "efficient", "reasoning", "agent", "multimodal")
        hits = sum(1 for keyword in keywords if keyword in text)
        cited_by_count = int(paper.metadata.get("cited_by_count", 0) or 0)
        score = min(1.0, hits * 0.12 + min(cited_by_count, 20) * 0.01 + 0.2)
        return round(score, 3)

    def _load_prompt(self, filename: str, default_value: str) -> str:
        prompt_path = self.prompts_dir / filename
        if prompt_path.exists():
            return prompt_path.read_text(encoding="utf-8")
        return default_value

    @staticmethod
    def _clean_sentence(value: object) -> str:
        return " ".join(str(value or "").split()).strip()

    @staticmethod
    def _bounded_score(value: object, fallback: float) -> float:
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return fallback
        return round(max(0.0, min(1.0, numeric_value)), 3)
