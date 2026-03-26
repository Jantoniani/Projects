from __future__ import annotations

from pathlib import Path

from ai_research_agent.integrations.openalex_client import OpenAlexClient
from config import load_config


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, list[dict[str, object]]]:
        return {"results": []}


def test_openalex_search_adds_upper_date_bound(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    def fake_get(url: str, params: dict[str, object], headers: dict[str, str], timeout: int) -> _FakeResponse:
        captured["url"] = url
        captured["params"] = params
        captured["headers"] = headers
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("ai_research_agent.integrations.openalex_client.requests.get", fake_get)

    config = load_config(Path(tmp_path))
    client = OpenAlexClient(config)
    client.search(query="Agentic AI", days=7, max_results=10)

    filter_value = str(captured["params"]["filter"])
    assert "from_publication_date:" in filter_value
    assert "to_publication_date:" in filter_value
