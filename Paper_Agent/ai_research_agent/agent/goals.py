from __future__ import annotations

from dataclasses import dataclass

from config import AppConfig, ScoringWeights


@dataclass(frozen=True, slots=True)
class AgentGoals:
    primary_goal: str
    sub_goals: tuple[str, ...]
    constraints: tuple[str, ...]
    ranking_weights: ScoringWeights
    ranking_formula: str


def build_default_goals(config: AppConfig) -> AgentGoals:
    return AgentGoals(
        primary_goal="Find and summarize the most recent and relevant research papers that represent meaningful advancements in AI.",
        sub_goals=(
            "Retrieve recent papers from trustworthy free sources.",
            "Filter for papers that are actually about AI or the requested AI topic.",
            "Prioritize recency, novelty, relevance, and likely significance.",
            "Avoid duplicates and previously surfaced papers unless explicitly requested.",
            "Produce a digest that is easy to read and easy to automate later.",
        ),
        constraints=(
            "Prefer free or low-friction paper sources.",
            "Use OpenAI only for reasoning tasks such as summarization, classification, and optional relevance estimation.",
            "Do not hallucinate facts beyond the title, abstract, and metadata.",
            "Be transparent when significance is uncertain.",
            "Respect source limits and keep the design extensible.",
        ),
        ranking_weights=config.scoring_weights,
        ranking_formula=(
            "total_score = "
            f"{config.scoring_weights.relevance:.2f} * relevance_score + "
            f"{config.scoring_weights.recency:.2f} * recency_score + "
            f"{config.scoring_weights.novelty:.2f} * novelty_score + "
            f"{config.scoring_weights.significance:.2f} * significance_score"
        ),
    )

