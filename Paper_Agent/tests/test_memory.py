from __future__ import annotations

from datetime import date

from ai_research_agent.agent.memory import MemoryManager, WorkingMemory
from ai_research_agent.models.paper import Paper
from ai_research_agent.storage.sqlite_store import SQLiteStore


def test_memory_manager_persists_surfaced_papers(tmp_path) -> None:
    store = SQLiteStore(tmp_path / "agent_state.sqlite3")
    manager = MemoryManager(store)
    paper = Paper(
        id="arxiv:1234",
        source="arXiv",
        title="Persistent Paper",
        abstract="A machine learning paper.",
        authors=["Ada"],
        published_date=date(2026, 3, 21),
        url="https://example.org/paper",
    )
    working_memory = WorkingMemory(
        run_id="run-1",
        run_timestamp="2026-03-22T10:45:00-04:00",
        active_topic="latest AI advancements",
        raw_retrieved_papers=[paper],
        selected_papers=[paper],
    )

    manager.save_memory(
        working_memory=working_memory,
        output_path=tmp_path / "report.md",
        lookback_days=7,
        query_text="artificial intelligence",
    )
    snapshot = manager.load_memory()

    assert paper.id in snapshot.surfaced_ids
    assert paper.canonical_key() in snapshot.surfaced_keys
    assert manager.should_skip(
        Paper(
            id="openalex:999",
            source="OpenAlex",
            title="Persistent Paper",
            abstract="A machine learning paper.",
            authors=["Ada"],
            published_date=date(2026, 3, 21),
            url="https://example.org/other",
        ),
        snapshot,
    )

