from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ai_research_agent.agent.goals import AgentGoals, build_default_goals
from ai_research_agent.agent.memory import MemoryManager
from ai_research_agent.integrations.arxiv_client import ArxivClient
from ai_research_agent.integrations.llm_client import LLMClient
from ai_research_agent.integrations.openalex_client import OpenAlexClient
from ai_research_agent.models.paper import Paper
from ai_research_agent.output.file_writer import FileWriter
from ai_research_agent.output.json_writer import JSONWriter
from ai_research_agent.output.markdown_writer import MarkdownWriter
from ai_research_agent.storage.sqlite_store import SQLiteStore
from config import AppConfig, ensure_runtime_dirs


class PaperSource(Protocol):
    source_name: str

    def search(self, query: str, days: int, max_results: int) -> list[Paper]:
        ...


@dataclass(slots=True)
class AgentEnvironment:
    config: AppConfig
    goals: AgentGoals
    sources: dict[str, PaperSource]
    llm_client: LLMClient
    memory_manager: MemoryManager
    markdown_writer: MarkdownWriter
    json_writer: JSONWriter
    file_writer: FileWriter


def build_environment(config: AppConfig) -> AgentEnvironment:
    ensure_runtime_dirs(config)
    goals = build_default_goals(config)
    sqlite_store = SQLiteStore(config.sqlite_path)
    return AgentEnvironment(
        config=config,
        goals=goals,
        sources={
            "arxiv": ArxivClient(config),
            "openalex": OpenAlexClient(config),
        },
        llm_client=LLMClient(
            prompts_dir=config.prompts_dir,
            api_key=config.openai_api_key,
            model=config.openai_model,
        ),
        memory_manager=MemoryManager(sqlite_store),
        markdown_writer=MarkdownWriter(),
        json_writer=JSONWriter(),
        file_writer=FileWriter(),
    )

