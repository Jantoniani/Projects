from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.utils import ensure_directory


PLACEHOLDER_VALUES = {
    "",
    "none",
    "null",
    "changeme",
    "your_openai_api_key_here",
    "your_tavily_api_key_here",
    "your_arize_api_key_here",
    "your_arize_space_id_here",
}


def _optional_env(name: str) -> str | None:
    value = (os.getenv(name) or "").strip()
    if value.lower() in PLACEHOLDER_VALUES:
        return None
    return value


def _env_bool(name: str, default: bool = False) -> bool:
    value = (os.getenv(name) or "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class AppConfig:
    openai_api_key: str | None
    openai_model: str
    openai_temperature: float
    search_provider: str
    tavily_api_key: str | None
    arize_api_key: str | None
    arize_space_id: str | None
    arize_project_name: str
    arize_tracing_enabled: bool
    output_dir: Path
    data_dir: Path

    @classmethod
    def from_env(cls, output_dir: str | Path = "outputs") -> "AppConfig":
        load_dotenv()

        raw_temperature = os.getenv("OPENAI_TEMPERATURE", "0.2")
        try:
            temperature = float(raw_temperature)
        except ValueError:
            temperature = 0.2

        config = cls(
            openai_api_key=_optional_env("OPENAI_API_KEY"),
            openai_model=_optional_env("OPENAI_MODEL") or "gpt-4o",
            openai_temperature=temperature,
            search_provider=(_optional_env("SEARCH_PROVIDER") or "mock").lower(),
            tavily_api_key=_optional_env("TAVILY_API_KEY"),
            arize_api_key=_optional_env("ARIZE_API_KEY"),
            arize_space_id=_optional_env("ARIZE_SPACE_ID"),
            arize_project_name=_optional_env("ARIZE_PROJECT_NAME") or "gtm-account-research-agent",
            arize_tracing_enabled=_env_bool("ARIZE_TRACING_ENABLED", default=False),
            output_dir=Path(output_dir),
            data_dir=Path("data"),
        )
        config.ensure_output_dirs()
        return config

    @property
    def account_briefs_dir(self) -> Path:
        return self.output_dir / "account_briefs"

    @property
    def agent_runs_path(self) -> Path:
        return self.output_dir / "agent_runs.jsonl"

    @property
    def trace_log_path(self) -> Path:
        return self.output_dir / "traces.jsonl"

    @property
    def eval_results_path(self) -> Path:
        return self.output_dir / "eval_results.jsonl"

    @property
    def icp_rubric_path(self) -> Path:
        return self.data_dir / "icp_rubric.json"

    @property
    def sample_accounts_path(self) -> Path:
        return self.data_dir / "sample_accounts.jsonl"

    def ensure_output_dirs(self) -> None:
        ensure_directory(self.output_dir)
        ensure_directory(self.account_briefs_dir)

    def safe_status(self) -> dict[str, str]:
        search_provider = self.search_provider
        if search_provider != "tavily" or not self.tavily_api_key:
            search_provider = "mock"

        return {
            "OPENAI_API_KEY": "configured" if self.openai_api_key else "not configured",
            "OPENAI_MODEL": self.openai_model,
            "SEARCH_PROVIDER": search_provider,
            "TAVILY_API_KEY": "configured" if self.tavily_api_key else "not configured",
            "ARIZE_TRACING_ENABLED": "true" if self.arize_tracing_enabled else "false",
            "ARIZE_API_KEY": "configured" if self.arize_api_key else "not configured",
            "ARIZE_SPACE_ID": "configured" if self.arize_space_id else "not configured",
            "ARIZE_PROJECT_NAME": self.arize_project_name,
        }
