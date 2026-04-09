import pytest
from pydantic import ValidationError

from src.config import AppConfig
from src.models import AgentEvent, ParsedRequest, SearchResult
from src.planner import parse_user_request


def test_search_result_requires_http_url() -> None:
    with pytest.raises(ValidationError):
        SearchResult(title="Bad URL", url="ftp://example.com/file", rank=1)


def test_agent_event_progress_validation() -> None:
    with pytest.raises(ValidationError):
        AgentEvent(
            event_type="run_started",
            step="start",
            message="bad progress",
            progress_percent=120,
        )


def test_planner_parses_no_email_and_defaults_recipient(tmp_path) -> None:
    config = AppConfig(
        default_recipient_email="reader@example.com",
        outputs_dir=tmp_path,
    )

    parsed = parse_user_request(
        "Look up recent news on multimodal agents, summarize the top 3 results, but don’t email it yet",
        config=config,
    )

    assert isinstance(parsed, ParsedRequest)
    assert parsed.search_topic == "recent news on multimodal agents"
    assert parsed.num_results == 3
    assert parsed.send_email is False
    assert parsed.recipient_email == "reader@example.com"
