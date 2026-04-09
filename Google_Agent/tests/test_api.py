from collections.abc import Iterator

from fastapi.testclient import TestClient

from src.interfaces import api as api_module
from src.models import AgentEvent, AgentRunResult, FinalSummary, ParsedRequest, SearchResult, SourceSummary


client = TestClient(api_module.app)


def _fake_result() -> AgentRunResult:
    parsed = ParsedRequest(
        original_message="Find MCP Python tutorials",
        search_topic="MCP Python tutorials",
        num_results=1,
        send_email=False,
        recipient_email="reader@example.com",
    )
    source = SearchResult(
        title="MCP Tutorial",
        url="https://example.com/tutorial",
        snippet="Guide",
        rank=1,
    )
    summary = SourceSummary(
        url="https://example.com/tutorial",
        title="MCP Tutorial",
        summary="MCP helps connect tools.",
        key_points=["Use server-side tools."],
        caveats=[],
    )
    return AgentRunResult(
        success=True,
        user_message=parsed.original_message,
        parsed_request=parsed,
        selected_results=[source],
        final_summary=FinalSummary(
            executive_summary="MCP tutorials focus on tool wiring.",
            source_summaries=[summary],
            cross_source_takeaway="Typed contracts are useful.",
            sources=[source],
        ),
        warnings=[],
        errors=[],
        artifact_paths={"run_json": "C:/tmp/latest_run.json"},
        events=[
            AgentEvent(
                event_type="run_started",
                step="start",
                message="Agent run started.",
                progress_percent=0,
            )
        ],
    )


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_run_agent_endpoint_uses_mocked_core(monkeypatch) -> None:
    monkeypatch.setattr(api_module, "run_agent", lambda user_message, dry_run=False, config=None: _fake_result())

    response = client.post(
        "/run-agent",
        json={"user_message": "Find MCP Python tutorials", "dry_run": True},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    assert payload["parsed_request"]["search_topic"] == "MCP Python tutorials"
    assert payload["final_summary"]["executive_summary"] == "MCP tutorials focus on tool wiring."


def test_run_agent_stream_endpoint_returns_sse(monkeypatch) -> None:
    def fake_stream(user_message: str, dry_run: bool = False, config=None) -> Iterator[AgentEvent]:
        yield AgentEvent(
            event_type="run_started",
            step="start",
            message="Agent run started.",
            progress_percent=0,
        )
        yield AgentEvent(
            event_type="run_completed",
            step="complete",
            message="Done",
            progress_percent=100,
            data={"result": _fake_result().model_dump(mode="json")},
        )

    monkeypatch.setattr(api_module, "run_agent_stream", fake_stream)

    response = client.post(
        "/run-agent/stream",
        json={"user_message": "Find MCP Python tutorials", "dry_run": True},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: run_started" in response.text
    assert "event: run_completed" in response.text
    assert '"success":true' in response.text.replace(" ", "")
