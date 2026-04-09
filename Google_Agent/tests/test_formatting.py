from src.actions.synthesize import format_email
from src.models import FinalSummary, ParsedRequest, SearchResult, SourceSummary


def test_format_email_contains_summary_sections() -> None:
    parsed = ParsedRequest(
        original_message="Find recent articles on MCP and email me a summary",
        search_topic="MCP in Python",
        num_results=3,
        send_email=True,
        recipient_email="reader@example.com",
    )
    results = [
        SearchResult(
            title="Intro to MCP",
            url="https://example.com/mcp",
            snippet="Overview",
            rank=1,
        )
    ]
    source_summary = SourceSummary(
        url="https://example.com/mcp",
        title="Intro to MCP",
        summary="MCP standardizes how models call tools.",
        key_points=["Tools are exposed through servers."],
        caveats=["Single-source example."],
    )
    final_summary = FinalSummary(
        executive_summary="MCP helps agent systems connect to tools through a common protocol.",
        source_summaries=[source_summary],
        cross_source_takeaway="Python support is practical for lightweight tool orchestration.",
        sources=results,
    )

    subject, body = format_email(final_summary, parsed)

    assert subject == "Research summary: MCP in Python"
    assert "Executive Summary" in body
    assert "Cross-Source Takeaway" in body
    assert "https://example.com/mcp" in body
    assert "MCP standardizes how models call tools." in body
