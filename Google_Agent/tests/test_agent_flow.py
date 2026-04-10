from src import agent as agent_module
from src.actions.search import prioritize_search_results, select_top_results
from src.config import AppConfig
from src.models import (
    EmailSendResult,
    FinalSummary,
    PageContent,
    ParsedRequest,
    SearchResult,
    SourceSummary,
)


class FakeMCPClient:
    def call_search_tool(self, query: str, num_results: int):
        return {
            "structuredContent": {
                "results": [
                    {
                        "title": "Structured Result",
                        "url": "https://example.com/structured",
                        "snippet": "A useful structured result.",
                        "raw_content": "Search raw content for structured result fallback support.",
                        "rank": 1,
                    }
                ]
            }
        }

    def call_extract_tool(self, urls, *, query: str | None = None):
        url = urls if isinstance(urls, str) else urls[0]
        return {
            "results": [
                {
                    "url": url,
                    "title": "Structured Result",
                    "raw_content": "Structured result content for summarization.",
                }
            ]
        }


class FallbackOnlyMCPClient:
    def call_search_tool(self, query: str, num_results: int):
        return {
            "structuredContent": {
                "results": [
                    {
                        "title": "Fallback Source",
                        "url": "https://example.com/fallback",
                        "snippet": "A fallback candidate.",
                        "raw_content": "Fallback raw content from Tavily search is long enough to summarize safely.",
                        "rank": 1,
                    }
                ]
            }
        }

    def call_extract_tool(self, urls, *, query: str | None = None):
        url = urls if isinstance(urls, str) else urls[0]
        return {
            "results": [],
            "failed_results": [
                {
                    "url": url,
                    "error": "Dynamic page could not be extracted.",
                }
            ],
        }


class ZeroSourceMCPClient:
    def call_search_tool(self, query: str, num_results: int):
        return {
            "structuredContent": {
                "results": [
                    {
                        "title": "Broken Source",
                        "url": "https://example.com/broken",
                        "snippet": "A broken candidate.",
                        "rank": 1,
                    }
                ]
            }
        }

    def call_extract_tool(self, urls, *, query: str | None = None):
        url = urls if isinstance(urls, str) else urls[0]
        return {
            "results": [],
            "failed_results": [
                {
                    "url": url,
                    "error": "Blocked by the target site.",
                }
            ],
        }


def _fake_results() -> list[SearchResult]:
    return [
        SearchResult(title="Third", url="https://example.com/3", snippet="c", rank=3),
        SearchResult(title="First", url="https://example.com/1", snippet="a", rank=1),
        SearchResult(title="Second", url="https://example.com/2", snippet="b", rank=2),
        SearchResult(title="Duplicate", url="https://example.com/2", snippet="dup", rank=4),
    ]


def test_select_top_results_returns_top_3_unique_urls() -> None:
    selected = select_top_results(_fake_results(), k=3)

    assert [item.url for item in selected] == [
        "https://example.com/1",
        "https://example.com/2",
        "https://example.com/3",
    ]


def test_prioritize_search_results_deprioritizes_youtube_and_medium() -> None:
    results = [
        SearchResult(title="YouTube", url="https://www.youtube.com/watch?v=1", snippet="video", rank=1),
        SearchResult(title="Normal", url="https://example.com/article", snippet="article", rank=2),
        SearchResult(title="Medium", url="https://medium.com/@writer/post", snippet="post", rank=3),
    ]

    prioritized = prioritize_search_results(results)

    assert [item.url for item in prioritized] == [
        "https://example.com/article",
        "https://medium.com/@writer/post",
        "https://www.youtube.com/watch?v=1",
    ]


def test_run_agent_handles_one_failed_fetch_and_saves_dry_run_artifacts(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)

    parsed_request = ParsedRequest(
        original_message="Find recent AI agent articles and email me a summary",
        search_topic="AI agent articles",
        num_results=3,
        send_email=True,
        recipient_email="reader@example.com",
    )
    selected_results = [
        SearchResult(title="YouTube", url="https://www.youtube.com/watch?v=1", snippet="video", rank=1),
        SearchResult(title="One", url="https://example.com/1", snippet="a", rank=2),
        SearchResult(title="Two", url="https://example.com/2", snippet="b", rank=3),
        SearchResult(title="Three", url="https://example.com/3", snippet="c", rank=4),
        SearchResult(title="Four", url="https://example.com/4", snippet="d", rank=5),
    ]
    fetch_calls: list[str] = []

    def fake_parse_user_request(message: str, config=None):
        return parsed_request

    def fake_search_web(topic: str, *, num_results=3, config=None, mcp_client=None):
        return selected_results

    def fake_fetch_page_content(
        url: str,
        *,
        query=None,
        fallback_title=None,
        search_raw_content=None,
        config=None,
        mcp_client=None,
    ):
        fetch_calls.append(url)
        if url.endswith("/2"):
            return PageContent(
                url=url,
                title="Two",
                extracted_text="",
                retrieval_ok=False,
                warning="Fetch failed for test case",
            )
        return PageContent(
            url=url,
            title=f"Title {url[-1]}",
            extracted_text=f"Source {url[-1]} says Python agents can use MCP for tools.",
            retrieval_ok=True,
            warning=None,
        )

    def fake_summarize_source(page_content, search_result, topic, *, config=None):
        if not page_content.retrieval_ok:
            return SourceSummary(
                url=search_result.url,
                title=search_result.title,
                summary="Could not retrieve source.",
                key_points=[],
                caveats=[page_content.warning or "unknown"],
            )
        return SourceSummary(
            url=search_result.url,
            title=search_result.title,
            summary=f"Summary for {search_result.title}",
            key_points=[f"Key point from {search_result.title}"],
            caveats=[],
        )

    def fake_synthesize_final_summary(parsed_request, source_summaries, selected_results, *, config=None):
        return FinalSummary(
            executive_summary="Two sources succeeded and one failed gracefully.",
            source_summaries=source_summaries,
            cross_source_takeaway="The pipeline continued despite one failed fetch.",
            sources=selected_results,
        )

    def fake_send_email(*args, **kwargs):
        raise AssertionError("send_email should not be called in dry-run mode")

    monkeypatch.setattr(agent_module, "parse_user_request", fake_parse_user_request)
    monkeypatch.setattr(agent_module, "search_web", fake_search_web)
    monkeypatch.setattr(agent_module, "fetch_page_content", fake_fetch_page_content)
    monkeypatch.setattr(agent_module, "summarize_source", fake_summarize_source)
    monkeypatch.setattr(agent_module, "synthesize_final_summary", fake_synthesize_final_summary)
    monkeypatch.setattr(agent_module, "send_email", fake_send_email)

    result = agent_module.run_agent(
        "Find recent AI agent articles and email me a summary",
        dry_run=True,
        config=config,
    )

    assert result.success is True
    assert result.final_summary is not None
    assert result.selected_results[0].url == "https://example.com/1"
    assert result.selected_results[-1].url == "https://example.com/4"
    assert "https://www.youtube.com/watch?v=1" not in fetch_calls
    assert any("Extraction failed for source: https://example.com/2." in warning for warning in result.warnings)
    assert result.email_result is not None
    assert result.email_result.attempted is False
    assert result.artifact_paths["run_json"].endswith("latest_run.json")
    assert result.artifact_paths["email_txt"].endswith("latest_email.txt")


def test_run_agent_stream_emits_expected_event_sequence(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)

    parsed_request = ParsedRequest(
        original_message="Find MCP examples but don't email it",
        search_topic="MCP examples",
        num_results=1,
        send_email=False,
        recipient_email="reader@example.com",
    )
    search_result = SearchResult(
        title="MCP Python",
        url="https://example.com/mcp",
        snippet="Guide",
        rank=1,
    )
    source_summary = SourceSummary(
        url="https://example.com/mcp",
        title="MCP Python",
        summary="MCP connects agents to tools.",
        key_points=["Use typed tool contracts."],
        caveats=[],
    )

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)
    monkeypatch.setattr(
        agent_module,
        "search_web",
        lambda topic, *, num_results=3, config=None, mcp_client=None: [search_result],
    )
    monkeypatch.setattr(
        agent_module,
        "fetch_page_content",
        lambda url, *, query=None, fallback_title=None, search_raw_content=None, config=None, mcp_client=None: PageContent(
            url=url,
            title="MCP Python",
            extracted_text="MCP connects agents to tools using a protocol.",
            retrieval_ok=True,
            warning=None,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "summarize_source",
        lambda page_content, search_result, topic, *, config=None: source_summary,
    )
    monkeypatch.setattr(
        agent_module,
        "synthesize_final_summary",
        lambda parsed_request, source_summaries, selected_results, *, config=None: FinalSummary(
            executive_summary="MCP is useful for tool access.",
            source_summaries=source_summaries,
            cross_source_takeaway="A typed protocol simplifies integration.",
            sources=selected_results,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "send_email",
        lambda *args, **kwargs: EmailSendResult(attempted=False, sent=False),
    )

    events = list(
        agent_module.run_agent_stream(
            "Find MCP examples but don't email it",
            dry_run=False,
            config=config,
        )
    )

    event_types = [event.event_type for event in events]
    assert event_types[0] == "run_started"
    assert "request_parsed" in event_types
    assert "search_started" in event_types
    assert "fetch_started" in event_types
    assert "source_summarized" in event_types
    assert "synthesis_completed" in event_types
    assert "artifact_saved" in event_types
    assert event_types[-1] == "run_completed"
    assert events[-1].data is not None
    assert events[-1].data["result"]["success"] is True


def test_run_agent_succeeds_with_fewer_than_three_usable_sources(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)
    parsed_request = ParsedRequest(
        original_message="Find sources on AI agents",
        search_topic="AI agents",
        num_results=3,
        send_email=True,
        recipient_email="reader@example.com",
    )
    candidate_results = [
        SearchResult(title="Video", url="https://youtu.be/demo", snippet="video", rank=1),
        SearchResult(title="One", url="https://example.com/1", snippet="a", rank=2),
        SearchResult(title="Two", url="https://example.com/2", snippet="b", rank=3),
    ]

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)
    monkeypatch.setattr(
        agent_module,
        "search_web",
        lambda topic, *, num_results=3, config=None, mcp_client=None: candidate_results,
    )
    monkeypatch.setattr(
        agent_module,
        "fetch_page_content",
        lambda url, *, query=None, fallback_title=None, search_raw_content=None, config=None, mcp_client=None: PageContent(
            url=url,
            title=fallback_title,
            extracted_text=f"Extracted text for {url}",
            retrieval_ok=True,
            warning=None,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "summarize_source",
        lambda page_content, search_result, topic, *, config=None: SourceSummary(
            url=search_result.url,
            title=search_result.title,
            summary=f"Summary for {search_result.title}",
            key_points=[search_result.title],
            caveats=[],
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "synthesize_final_summary",
        lambda parsed_request, source_summaries, selected_results, *, config=None: FinalSummary(
            executive_summary="Used available sources successfully.",
            source_summaries=source_summaries,
            cross_source_takeaway="The agent degrades gracefully when only two sources are usable.",
            sources=selected_results,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "send_email",
        lambda *args, **kwargs: EmailSendResult(
            attempted=True,
            sent=True,
            recipient_email="reader@example.com",
            subject="Summary",
            provider_message="Sent in test.",
        ),
    )

    result = agent_module.run_agent(
        "Find sources on AI agents",
        dry_run=False,
        config=config,
    )

    assert result.success is True
    assert len(result.selected_results) == 2
    assert any("Only found 2 usable source(s)" in warning for warning in result.warnings)
    assert result.email_result is not None
    assert result.email_result.sent is True


def test_run_agent_proceeds_past_search_with_tavily_success_payload(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)
    parsed_request = ParsedRequest(
        original_message="Find structured Tavily results",
        search_topic="structured Tavily results",
        num_results=1,
        send_email=False,
        recipient_email="reader@example.com",
    )

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)
    monkeypatch.setattr(
        agent_module,
        "summarize_source",
        lambda page_content, search_result, topic, *, config=None: SourceSummary(
            url=search_result.url,
            title=search_result.title,
            summary="Summary for structured result.",
            key_points=["Structured Tavily payloads normalize correctly."],
            caveats=[],
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "synthesize_final_summary",
        lambda parsed_request, source_summaries, selected_results, *, config=None: FinalSummary(
            executive_summary="The agent proceeded past search successfully.",
            source_summaries=source_summaries,
            cross_source_takeaway="Structured Tavily results now work end to end.",
            sources=selected_results,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "send_email",
        lambda *args, **kwargs: EmailSendResult(attempted=False, sent=False),
    )

    result = agent_module.run_agent(
        "Find structured Tavily results",
        dry_run=True,
        config=config,
        mcp_client=FakeMCPClient(),
    )

    assert result.success is True
    assert len(result.selected_results) == 1
    assert result.selected_results[0].url == "https://example.com/structured"
    assert result.final_summary is not None


def test_run_agent_uses_search_raw_content_fallback_when_extract_fails(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)
    parsed_request = ParsedRequest(
        original_message="Find fallback-capable Tavily results",
        search_topic="fallback-capable Tavily results",
        num_results=1,
        send_email=False,
        recipient_email="reader@example.com",
    )

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)
    monkeypatch.setattr(
        agent_module,
        "summarize_source",
        lambda page_content, search_result, topic, *, config=None: SourceSummary(
            url=search_result.url,
            title=search_result.title,
            summary="Summary built from Tavily search raw content fallback.",
            key_points=["Fallback content remained usable."],
            caveats=[],
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "synthesize_final_summary",
        lambda parsed_request, source_summaries, selected_results, *, config=None: FinalSummary(
            executive_summary="The agent used fallback content successfully.",
            source_summaries=source_summaries,
            cross_source_takeaway="Search raw content can cover extract gaps.",
            sources=selected_results,
        ),
    )
    monkeypatch.setattr(
        agent_module,
        "send_email",
        lambda *args, **kwargs: EmailSendResult(attempted=False, sent=False),
    )

    result = agent_module.run_agent(
        "Find fallback-capable Tavily results",
        dry_run=True,
        config=config,
        mcp_client=FallbackOnlyMCPClient(),
    )

    assert result.success is True
    assert len(result.selected_results) == 1
    assert any("Used Tavily search raw content fallback for source:" in warning for warning in result.warnings)


def test_run_agent_fails_clearly_when_zero_usable_sources_exist(monkeypatch, tmp_path) -> None:
    config = AppConfig(default_recipient_email="reader@example.com", outputs_dir=tmp_path)
    parsed_request = ParsedRequest(
        original_message="Find impossible sources",
        search_topic="impossible sources",
        num_results=1,
        send_email=False,
        recipient_email="reader@example.com",
    )

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)

    result = agent_module.run_agent(
        "Find impossible sources",
        dry_run=True,
        config=config,
        mcp_client=ZeroSourceMCPClient(),
    )

    assert result.success is False
    assert (
        result.errors[0]
        == "No usable sources could be extracted from the search results."
    )
    assert any("Extraction failed for https://example.com/broken:" in warning for warning in result.warnings)


def test_run_agent_failure_is_sanitized_and_artifacts_do_not_leak_secret(monkeypatch, tmp_path) -> None:
    secret = "tvly-secret-key"
    config = AppConfig(
        default_recipient_email="reader@example.com",
        outputs_dir=tmp_path,
        tavily_mcp_auth_token=secret,
    )
    parsed_request = ParsedRequest(
        original_message="Find AI news",
        search_topic="AI news",
        num_results=3,
        send_email=False,
        recipient_email="reader@example.com",
    )

    monkeypatch.setattr(agent_module, "parse_user_request", lambda message, config=None: parsed_request)
    monkeypatch.setattr(
        agent_module,
        "search_web",
        lambda topic, *, num_results=3, config=None, mcp_client=None: (_ for _ in ()).throw(
            RuntimeError(f"Remote MCP failed: https://mcp.tavily.com/mcp/?tavilyApiKey={secret}")
        ),
    )

    result = agent_module.run_agent("Find AI news", dry_run=True, config=config)
    run_json = (tmp_path / "latest_run.json").read_text(encoding="utf-8")
    events = list(agent_module.run_agent_stream("Find AI news", dry_run=True, config=config))

    assert result.success is False
    assert secret not in result.errors[0]
    assert "***REDACTED***" in result.errors[0]
    assert secret not in run_json
    assert events[-1].event_type == "run_failed"
    assert secret not in events[-1].message
    assert "***REDACTED***" in events[-1].message
