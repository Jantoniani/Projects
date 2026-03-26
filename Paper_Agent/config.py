from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    return int(raw_value) if raw_value else default


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    return float(raw_value) if raw_value else default


@dataclass(frozen=True, slots=True)
class ScoringWeights:
    relevance: float = 0.40
    recency: float = 0.30
    novelty: float = 0.20
    significance: float = 0.10


@dataclass(frozen=True, slots=True)
class AppConfig:
    base_dir: Path
    data_dir: Path
    reports_dir: Path
    prompts_dir: Path
    sqlite_path: Path
    default_topic: str
    default_days: int
    default_max_results: int
    search_timeout_seconds: int
    openai_api_key: str | None
    openai_model: str
    openalex_contact_email: str | None
    user_agent: str
    arxiv_categories: tuple[str, ...]
    planner_min_results: int
    planner_expanded_days: int
    planner_max_days: int
    scoring_weights: ScoringWeights = field(default_factory=ScoringWeights)


def load_config(base_dir: Path | None = None) -> AppConfig:
    root = (base_dir or Path(__file__).resolve().parent).resolve()
    data_dir = root / "data"
    reports_dir = root / "reports"
    prompts_dir = root / "ai_research_agent" / "prompts"
    sqlite_path = data_dir / "agent_state.sqlite3"

    return AppConfig(
        base_dir=root,
        data_dir=data_dir,
        reports_dir=reports_dir,
        prompts_dir=prompts_dir,
        sqlite_path=sqlite_path,
        default_topic=os.getenv("AI_RESEARCH_AGENT_DEFAULT_TOPIC", "latest AI advancements"),
        default_days=_env_int("AI_RESEARCH_AGENT_DEFAULT_DAYS", 7),
        default_max_results=_env_int("AI_RESEARCH_AGENT_DEFAULT_MAX_RESULTS", 10),
        search_timeout_seconds=_env_int("AI_RESEARCH_AGENT_TIMEOUT_SECONDS", 20),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        openalex_contact_email=os.getenv("OPENALEX_CONTACT_EMAIL"),
        user_agent=os.getenv("AI_RESEARCH_AGENT_USER_AGENT", "ai-research-agent/0.1"),
        arxiv_categories=(
            "cs.AI",
            "cs.CL",
            "cs.CV",
            "cs.LG",
            "cs.MA",
            "stat.ML",
        ),
        planner_min_results=_env_int("AI_RESEARCH_AGENT_PLANNER_MIN_RESULTS", 3),
        planner_expanded_days=_env_int("AI_RESEARCH_AGENT_PLANNER_EXPANDED_DAYS", 14),
        planner_max_days=_env_int("AI_RESEARCH_AGENT_PLANNER_MAX_DAYS", 30),
        scoring_weights=ScoringWeights(
            relevance=_env_float("AI_RESEARCH_AGENT_WEIGHT_RELEVANCE", 0.40),
            recency=_env_float("AI_RESEARCH_AGENT_WEIGHT_RECENCY", 0.30),
            novelty=_env_float("AI_RESEARCH_AGENT_WEIGHT_NOVELTY", 0.20),
            significance=_env_float("AI_RESEARCH_AGENT_WEIGHT_SIGNIFICANCE", 0.10),
        ),
    )


def ensure_runtime_dirs(config: AppConfig) -> None:
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    config.prompts_dir.mkdir(parents=True, exist_ok=True)
