from __future__ import annotations

from dataclasses import dataclass, field

from config import AppConfig


@dataclass(slots=True)
class SearchPlan:
    topic: str
    queries: list[str]
    days: int
    per_query_limit: int
    notes: list[str] = field(default_factory=list)
    expanded: bool = False


class RuleBasedPlanner:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def build_plan(self, topic: str, days: int, max_results: int) -> SearchPlan:
        normalized_topic = topic.strip() or self.config.default_topic
        queries = self._build_queries(normalized_topic)
        notes = []
        if self._is_general_topic(normalized_topic):
            notes.append("Using a broad AI-advancements search strategy across multiple AI subtopics.")
        else:
            notes.append("Using the requested topic plus focused subqueries to keep the search relevant.")
        return SearchPlan(
            topic=normalized_topic,
            queries=queries,
            days=days,
            per_query_limit=max(6, max_results * 2),
            notes=notes,
            expanded=False,
        )

    def maybe_expand_plan(self, plan: SearchPlan, relevant_count: int) -> SearchPlan | None:
        if relevant_count >= self.config.planner_min_results:
            return None
        if plan.days >= self.config.planner_max_days:
            return None

        expanded_days = min(
            max(plan.days * 2, self.config.planner_expanded_days),
            self.config.planner_max_days,
        )
        widened_queries = list(dict.fromkeys(plan.queries + self._broaden_queries(plan.topic)))
        notes = list(plan.notes)
        notes.append(
            f"Expanded the lookback window to {expanded_days} days because only {relevant_count} relevant paper(s) were found."
        )
        return SearchPlan(
            topic=plan.topic,
            queries=widened_queries,
            days=expanded_days,
            per_query_limit=plan.per_query_limit,
            notes=notes,
            expanded=True,
        )

    def _build_queries(self, topic: str) -> list[str]:
        if self._is_general_topic(topic):
            return [
                "artificial intelligence",
                "machine learning",
                "large language models",
                "multimodal reasoning",
            ]

        segments = [segment.strip() for segment in topic.split(",") if segment.strip()]
        if not segments:
            return [topic]
        return list(dict.fromkeys([topic, *segments]))

    def _broaden_queries(self, topic: str) -> list[str]:
        if self._is_general_topic(topic):
            return ["foundation models", "reasoning models"]
        return [topic, "artificial intelligence", "machine learning"]

    def _is_general_topic(self, topic: str) -> bool:
        normalized = topic.strip().lower()
        return normalized in {
            "",
            "ai",
            "artificial intelligence",
            self.config.default_topic.lower(),
            "latest ai advancements",
        }
