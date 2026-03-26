from __future__ import annotations

import json
from datetime import date

from ai_research_agent.models.paper import DigestReport, Paper
from ai_research_agent.output.file_writer import FileWriter
from ai_research_agent.output.json_writer import JSONWriter
from ai_research_agent.output.markdown_writer import MarkdownWriter


def _sample_report() -> DigestReport:
    paper = Paper(
        id="arxiv:1234",
        source="arXiv",
        title="Example Paper",
        abstract="A paper about multimodal reasoning.",
        authors=["Ada Example"],
        published_date=date(2026, 3, 21),
        url="https://arxiv.org/abs/1234",
        pdf_url="https://arxiv.org/pdf/1234.pdf",
        classification="Multimodal AI",
        summary="This is a concise summary.",
        why_it_matters="This matters because it improves multimodal reasoning.",
        recency_score=0.9,
        relevance_score=0.8,
        novelty_score=0.7,
        significance_score=0.6,
        total_score=0.79,
    )
    return DigestReport(
        title="AI Research Digest",
        run_timestamp="2026-03-22T10:45:00-04:00",
        topic="multimodal AI",
        lookback_days=7,
        sources_searched=["arXiv", "OpenAlex"],
        retrieved_count=12,
        selected_count=1,
        papers=[paper],
        planner_notes=["Used the requested topic plus focused subqueries."],
    )


def test_markdown_writer_renders_clickable_links() -> None:
    content = MarkdownWriter().render(_sample_report())

    assert "# AI Research Digest" in content
    assert "[Paper](https://arxiv.org/abs/1234)" in content
    assert "[PDF](https://arxiv.org/pdf/1234.pdf)" in content
    assert "Topic/query: multimodal AI" in content


def test_json_writer_and_file_writer_round_trip(tmp_path) -> None:
    report = _sample_report()
    json_content = JSONWriter().render(report)
    output_path = tmp_path / "report.json"
    FileWriter().write(json_content, output_path)

    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert loaded["title"] == "AI Research Digest"
    assert loaded["papers"][0]["title"] == "Example Paper"

