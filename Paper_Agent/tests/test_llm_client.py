from __future__ import annotations

from datetime import date

from ai_research_agent.integrations.llm_client import LLMClient
from ai_research_agent.models.paper import Paper


def test_llm_client_fallback_behavior_without_api_key(tmp_path) -> None:
    client = LLMClient(prompts_dir=tmp_path, api_key=None, model="gpt-4o-mini")
    paper = Paper(
        id="p1",
        source="arXiv",
        title="Agentic reasoning for language models",
        abstract="We introduce a novel reasoning agent for language models that improves planning reliability.",
        authors=["Ada Example"],
        published_date=date(2026, 3, 21),
        url="https://example.org/p1",
    )

    analysis = client.analyze_paper(paper, "LLM agents")

    assert client.is_available is False
    assert "reasoning agent" in analysis.summary.lower()
    assert analysis.classification in {"LLM Agents", "Reasoning Models", "General AI Research"}
    assert 0.0 <= analysis.relevance_score <= 1.0
    assert 0.0 <= analysis.significance_score <= 1.0
