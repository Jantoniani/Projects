from __future__ import annotations

from collections.abc import Callable
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ai_research_agent.agent.actions import (
    classify_paper_topic,
    dedupe_papers,
    filter_ai_relevant_papers,
    filter_recent_papers,
    generate_json_digest,
    generate_markdown_digest,
    load_memory,
    normalize_papers,
    save_memory,
    score_papers,
    search_arxiv,
    search_openalex,
    summarize_paper,
    write_report,
)
from ai_research_agent.agent.environment import AgentEnvironment
from ai_research_agent.agent.memory import PersistentMemorySnapshot, WorkingMemory
from ai_research_agent.agent.planner import RuleBasedPlanner, SearchPlan
from ai_research_agent.models.paper import DigestReport, Paper

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RunRequest:
    topic: str
    days: int
    max_results: int
    output_format: str
    save_path: str | None = None
    include_seen: bool = False
    force_refresh: bool = False


@dataclass(frozen=True, slots=True)
class RunSummary:
    topic: str
    retrieved_count: int
    selected_count: int
    output_path: Path
    sources: list[str]


class AgentRunner:
    def __init__(self, environment: AgentEnvironment) -> None:
        self.environment = environment
        self.planner = RuleBasedPlanner(environment.config)

    def run(
        self,
        request: RunRequest,
        progress_callback: Callable[[str], None] | None = None,
    ) -> RunSummary:
        timestamp = datetime.now().astimezone()
        topic = request.topic.strip() or self.environment.config.default_topic
        run_id = timestamp.strftime("%Y%m%d_%H%M%S")
        working_memory = WorkingMemory(
            run_id=run_id,
            run_timestamp=timestamp.isoformat(),
            active_topic=topic,
        )
        self._notify_progress(
            progress_callback,
            f"Starting run for topic '{topic}' with a {request.days}-day lookback window.",
        )
        self._notify_progress(progress_callback, "Loading persistent memory.")
        snapshot = load_memory(self.environment.memory_manager)

        self._notify_progress(progress_callback, "Planning search queries.")
        plan = self.planner.build_plan(topic=topic, days=request.days, max_results=request.max_results)
        working_memory.planner_notes = list(plan.notes)
        for note in plan.notes:
            self._notify_progress(progress_callback, f"Planner: {note}")

        candidate_papers = self._collect_candidates(
            plan,
            request,
            snapshot,
            working_memory,
            progress_callback,
        )
        initial_raw = list(working_memory.raw_retrieved_papers)
        initial_filtered = list(working_memory.filtered_papers)
        initial_rejected = list(working_memory.rejected_papers)
        initial_notes = list(working_memory.planner_notes)
        expanded_plan = self.planner.maybe_expand_plan(plan, len(candidate_papers))
        if expanded_plan is not None:
            self._notify_progress(
                progress_callback,
                f"Expanding search to {expanded_plan.days} days because only {len(candidate_papers)} paper(s) remained after filtering.",
            )
            expanded_candidates = self._collect_candidates(
                expanded_plan,
                request,
                snapshot,
                working_memory,
                progress_callback,
            )
            if len(expanded_candidates) > len(candidate_papers):
                candidate_papers = expanded_candidates
                plan = expanded_plan
                working_memory.planner_notes = list(expanded_plan.notes)
                self._notify_progress(
                    progress_callback,
                    f"Expanded search kept {len(candidate_papers)} candidate paper(s).",
                )
            else:
                working_memory.raw_retrieved_papers = initial_raw
                working_memory.filtered_papers = initial_filtered
                working_memory.rejected_papers = initial_rejected
                working_memory.planner_notes = initial_notes
                self._notify_progress(
                    progress_callback,
                    "Expanded search did not improve results, so the original candidate set was kept.",
                )

        self._notify_progress(
            progress_callback,
            f"Ranking {len(candidate_papers)} candidate paper(s).",
        )
        ranked_papers = score_papers(
            papers=candidate_papers,
            topic=topic,
            weights=self.environment.config.scoring_weights,
            now=timestamp,
        )
        working_memory.ranked_papers = ranked_papers
        selected_papers = ranked_papers[: request.max_results]

        llm_mode = "OpenAI-assisted" if self.environment.llm_client.is_available else "fallback heuristic"
        self._notify_progress(
            progress_callback,
            f"Summarizing and classifying {len(selected_papers)} selected paper(s) using {llm_mode} mode.",
        )
        for paper in selected_papers:
            summarize_paper(paper, topic, self.environment.llm_client)
            classify_paper_topic(paper, topic, self.environment.llm_client)

        working_memory.selected_papers = selected_papers

        report = DigestReport(
            title="AI Research Digest",
            run_timestamp=timestamp.isoformat(),
            topic=topic,
            lookback_days=plan.days,
            sources_searched=[source.source_name for source in self.environment.sources.values()],
            retrieved_count=len(working_memory.raw_retrieved_papers),
            selected_count=len(selected_papers),
            papers=selected_papers,
            planner_notes=working_memory.planner_notes,
            metadata={
                "ranking_formula": self.environment.goals.ranking_formula,
                "constraints": list(self.environment.goals.constraints),
                "rejected_papers": [
                    {
                        "paper_id": rejected.paper_id,
                        "title": rejected.title,
                        "source": rejected.source,
                        "reason": rejected.reason,
                    }
                    for rejected in working_memory.rejected_papers
                ],
            },
        )

        destination = self._resolve_output_path(
            request=request,
            topic=topic,
            run_timestamp=timestamp,
        )
        content = (
            generate_json_digest(report, self.environment.json_writer)
            if request.output_format == "json"
            else generate_markdown_digest(report, self.environment.markdown_writer)
        )
        self._notify_progress(
            progress_callback,
            f"Writing {request.output_format} report to {destination}.",
        )
        output_path = write_report(self.environment.file_writer, content, destination)
        self._notify_progress(progress_callback, "Saving run memory.")
        save_memory(
            memory_manager=self.environment.memory_manager,
            working_memory=working_memory,
            output_path=output_path,
            lookback_days=plan.days,
            query_text=" | ".join(plan.queries),
        )
        self._notify_progress(progress_callback, "Run completed.")
        return RunSummary(
            topic=topic,
            retrieved_count=len(working_memory.raw_retrieved_papers),
            selected_count=len(selected_papers),
            output_path=output_path,
            sources=[source.source_name for source in self.environment.sources.values()],
        )

    def _collect_candidates(
        self,
        plan: SearchPlan,
        request: RunRequest,
        snapshot: PersistentMemorySnapshot,
        working_memory: WorkingMemory,
        progress_callback: Callable[[str], None] | None = None,
    ) -> list[Paper]:
        self._notify_progress(
            progress_callback,
            f"Searching sources with {len(plan.queries)} quer{'y' if len(plan.queries) == 1 else 'ies'}.",
        )
        raw_papers = self._search_sources(plan, progress_callback)
        normalized_papers = normalize_papers(raw_papers)
        working_memory.raw_retrieved_papers = normalized_papers
        self._notify_progress(
            progress_callback,
            f"Retrieved {len(normalized_papers)} raw paper(s) before deduplication.",
        )

        working_memory.filtered_papers = []
        working_memory.rejected_papers = []

        deduped_papers, duplicates = dedupe_papers(normalized_papers)
        for paper in duplicates:
            working_memory.reject(paper, paper.rejection_reason or "Duplicate paper.")
        self._notify_progress(
            progress_callback,
            f"Deduplicated to {len(deduped_papers)} paper(s); removed {len(duplicates)} duplicate(s).",
        )

        recent_papers, stale_papers = filter_recent_papers(deduped_papers, days=plan.days, now=datetime.now().astimezone())
        for paper in stale_papers:
            working_memory.reject(paper, paper.rejection_reason or "Outside lookback window.")
        self._notify_progress(
            progress_callback,
            f"Recency filter kept {len(recent_papers)} paper(s); rejected {len(stale_papers)} by date.",
        )

        relevant_papers, irrelevant_papers = filter_ai_relevant_papers(
            recent_papers,
            topic=plan.topic,
            llm_client=self.environment.llm_client if self.environment.llm_client.is_available else None,
        )
        for paper in irrelevant_papers:
            working_memory.reject(paper, paper.rejection_reason or "Not AI relevant.")
        self._notify_progress(
            progress_callback,
            f"AI relevance filter kept {len(relevant_papers)} paper(s); rejected {len(irrelevant_papers)} as off-topic.",
        )

        if request.include_seen or request.force_refresh:
            unseen_papers = relevant_papers
            self._notify_progress(
                progress_callback,
                "Seen-paper filtering skipped because include-seen or force-refresh was enabled.",
            )
        else:
            unseen_papers = []
            for paper in relevant_papers:
                if self.environment.memory_manager.should_skip(paper, snapshot):
                    working_memory.reject(paper, "Previously surfaced in a prior run.")
                    continue
                unseen_papers.append(paper)
            skipped_seen = len(relevant_papers) - len(unseen_papers)
            self._notify_progress(
                progress_callback,
                f"Seen-paper filter kept {len(unseen_papers)} paper(s); skipped {skipped_seen} previously surfaced paper(s).",
            )

        working_memory.filtered_papers = unseen_papers
        return unseen_papers

    def _search_sources(
        self,
        plan: SearchPlan,
        progress_callback: Callable[[str], None] | None = None,
    ) -> list[Paper]:
        papers: list[Paper] = []
        for index, query in enumerate(plan.queries, start=1):
            LOGGER.info("Running source searches for query '%s'.", query)
            self._notify_progress(
                progress_callback,
                f"Query {index}/{len(plan.queries)}: searching arXiv and OpenAlex for '{query}'.",
            )
            arxiv_results = search_arxiv(
                client=self.environment.sources["arxiv"],
                query=query,
                days=plan.days,
                max_results=plan.per_query_limit,
            )
            openalex_results = search_openalex(
                client=self.environment.sources["openalex"],
                query=query,
                days=plan.days,
                max_results=plan.per_query_limit,
            )
            papers.extend(arxiv_results)
            papers.extend(openalex_results)
            self._notify_progress(
                progress_callback,
                f"Query {index}/{len(plan.queries)} returned {len(arxiv_results)} arXiv paper(s) and {len(openalex_results)} OpenAlex paper(s).",
            )
        return papers

    @staticmethod
    def _notify_progress(
        progress_callback: Callable[[str], None] | None,
        message: str,
    ) -> None:
        if progress_callback is not None:
            progress_callback(message)

    def _resolve_output_path(self, request: RunRequest, topic: str, run_timestamp: datetime) -> Path:
        if request.save_path:
            return Path(request.save_path).expanduser().resolve()

        normalized_topic = topic.strip().lower()
        if normalized_topic in {
            "",
            "ai",
            "artificial intelligence",
            "latest ai advancements",
            self.environment.config.default_topic.lower(),
        }:
            safe_topic = "ai_research"
        else:
            safe_topic = re.sub(r"[^a-z0-9]+", "_", normalized_topic).strip("_") or "ai_research"
        extension = "json" if request.output_format == "json" else "md"
        filename = f"{run_timestamp.strftime('%Y-%m-%d_%H%M%S')}_{safe_topic}_digest.{extension}"
        return (self.environment.config.reports_dir / filename).resolve()
