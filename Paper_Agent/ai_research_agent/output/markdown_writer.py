from __future__ import annotations

from ai_research_agent.models.paper import DigestReport, Paper


class MarkdownWriter:
    def render(self, report: DigestReport) -> str:
        lines = [
            f"# {report.title}",
            "",
            f"- Run timestamp: {report.run_timestamp}",
            f"- Topic/query: {report.topic}",
            f"- Lookback window: {report.lookback_days} day(s)",
            f"- Sources searched: {', '.join(report.sources_searched)}",
            f"- Papers retrieved: {report.retrieved_count}",
            f"- Papers selected: {report.selected_count}",
        ]
        if report.planner_notes:
            lines.append(f"- Planner notes: {' | '.join(report.planner_notes)}")

        for paper in report.papers:
            lines.extend(self._render_paper(paper))

        if not report.papers:
            lines.extend(
                [
                    "",
                    "## No papers selected",
                    "",
                    "The run completed successfully, but no papers passed the configured filters.",
                ]
            )

        return "\n".join(lines).strip() + "\n"

    def _render_paper(self, paper: Paper) -> list[str]:
        author_line = ", ".join(paper.authors) if paper.authors else "Unknown"
        published_line = paper.published_date.isoformat() if paper.published_date else "Unknown"
        pdf_line = f"[PDF]({paper.pdf_url})" if paper.pdf_url else "Not available"
        return [
            "",
            f"## {paper.title}",
            "",
            f"- Source: {paper.source}",
            f"- Published date: {published_line}",
            f"- Authors: {author_line}",
            f"- Topic classification: {paper.classification or 'Unclassified'}",
            f"- Paper link: [Paper]({paper.url})" if paper.url else "- Paper link: Not available",
            f"- PDF link: {pdf_line}",
            (
                "- Scores: "
                f"total={paper.total_score:.3f}, "
                f"relevance={paper.relevance_score:.3f}, "
                f"recency={paper.recency_score:.3f}, "
                f"novelty={paper.novelty_score:.3f}, "
                f"significance={paper.significance_score:.3f}"
            ),
            "",
            "**Summary**",
            paper.summary or "No summary available.",
            "",
            "**Why it matters**",
            paper.why_it_matters or "No significance note available.",
        ]

