from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ai_research_agent.models.paper import Paper
from ai_research_agent.storage.sqlite_store import SQLiteStore


@dataclass(slots=True)
class RejectedPaper:
    paper_id: str
    title: str
    source: str
    reason: str


@dataclass(slots=True)
class WorkingMemory:
    run_id: str
    run_timestamp: str
    active_topic: str
    raw_retrieved_papers: list[Paper] = field(default_factory=list)
    filtered_papers: list[Paper] = field(default_factory=list)
    ranked_papers: list[Paper] = field(default_factory=list)
    selected_papers: list[Paper] = field(default_factory=list)
    rejected_papers: list[RejectedPaper] = field(default_factory=list)
    planner_notes: list[str] = field(default_factory=list)

    def reject(self, paper: Paper, reason: str) -> None:
        paper.rejection_reason = reason
        self.rejected_papers.append(
            RejectedPaper(
                paper_id=paper.id,
                title=paper.title,
                source=paper.source,
                reason=reason,
            )
        )


@dataclass(slots=True)
class PersistentMemorySnapshot:
    seen_ids: set[str]
    seen_keys: set[str]
    surfaced_ids: set[str]
    surfaced_keys: set[str]
    prior_runs: list[dict[str, Any]]
    preferences: dict[str, Any]


class MemoryManager:
    def __init__(self, store: SQLiteStore) -> None:
        self.store = store

    def load_memory(self) -> PersistentMemorySnapshot:
        return PersistentMemorySnapshot(
            seen_ids=self.store.get_seen_ids(),
            seen_keys=self.store.get_seen_canonical_keys(),
            surfaced_ids=self.store.get_surfaced_ids(),
            surfaced_keys=self.store.get_surfaced_canonical_keys(),
            prior_runs=self.store.get_run_history(),
            preferences=self.store.load_preferences(),
        )

    def should_skip(self, paper: Paper, snapshot: PersistentMemorySnapshot) -> bool:
        return paper.id in snapshot.surfaced_ids or paper.canonical_key() in snapshot.surfaced_keys

    def save_memory(
        self,
        working_memory: WorkingMemory,
        output_path: Path,
        lookback_days: int,
        query_text: str,
    ) -> None:
        self.store.upsert_seen_papers(
            papers=working_memory.raw_retrieved_papers,
            run_id=working_memory.run_id,
            seen_at=working_memory.run_timestamp,
        )
        self.store.upsert_surfaced_papers(
            papers=working_memory.selected_papers,
            run_id=working_memory.run_id,
            topic=working_memory.active_topic,
            surfaced_at=working_memory.run_timestamp,
        )
        self.store.record_run(
            run_id=working_memory.run_id,
            started_at=working_memory.run_timestamp,
            topic=working_memory.active_topic,
            query_text=query_text,
            lookback_days=lookback_days,
            retrieved_count=len(working_memory.raw_retrieved_papers),
            selected_count=len(working_memory.selected_papers),
            output_path=str(output_path),
            metadata={
                "rejected_count": len(working_memory.rejected_papers),
                "planner_notes": working_memory.planner_notes,
            },
        )

