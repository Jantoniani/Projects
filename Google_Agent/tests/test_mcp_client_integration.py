import json
import logging

import pytest

from src.actions.fetch import fetch_page_content
from src.actions.search import search_web
from src.config import AppConfig
from src.mcp_client import MCPToolClient, _coerce_tool_names, _coerce_tool_payload
from src.models import AgentRunResult
from src.utils.files import save_run_artifacts
from src.utils.logging import configure_logging
from src.utils.redaction import redact_sensitive_data, redact_string


class FakeSearchClient:
    def __init__(self, payload):
        self.payload = payload

    def call_search_tool(self, query: str, num_results: int):
        return self.payload


class FakeExtractClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls: list[dict[str, object]] = []

    def call_extract_tool(self, urls, *, query: str | None = None):
        self.calls.append({"urls": urls, "query": query})
        return self.payload


class FakeContentBlock:
    def __init__(self, payload: dict[str, object]):
        self.payload = payload

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return self.payload


class FakeToolResult:
    def __init__(self, *, structured_content=None, content=None):
        self.structuredContent = structured_content
        self.content = content


class FakeListToolsResult:
    def __init__(self, tools):
        self.tools = tools


def test_redaction_helpers_redact_tavily_secrets_and_nested_objects() -> None:
    secret = "tvly-secret-key"
    raw_url = f"https://mcp.tavily.com/mcp/?tavilyApiKey={secret}&mode=search"

    redacted_url = redact_string(raw_url, secrets=[secret])
    redacted_object = redact_sensitive_data(
        {"url": raw_url, "note": f"token={secret}"},
        secrets=[secret],
    )

    assert secret not in redacted_url
    assert "***REDACTED***" in redacted_url
    assert secret not in json.dumps(redacted_object)


@pytest.mark.parametrize(
    ("payload", "expected_urls"),
    [
        (
            [{"title": "One", "url": "https://example.com/1", "snippet": "a"}],
            ["https://example.com/1"],
        ),
        (
            {"results": [{"title": "One", "url": "https://example.com/1"}]},
            ["https://example.com/1"],
        ),
        (
            {"structuredContent": {"results": [{"title": "One", "url": "https://example.com/1"}]}},
            ["https://example.com/1"],
        ),
        (
            {
                "structuredContent": {
                    "data": {
                        "results": [
                            {"title": "Nested", "url": "https://example.com/nested"},
                            {"title": "Invalid", "url": "mailto:test@example.com"},
                        ]
                    }
                }
            },
            ["https://example.com/nested"],
        ),
        (
            {
                "content": [
                    {
                        "type": "json",
                        "json": {
                            "results": [
                                {"title": "Object Payload", "link": "https://example.com/object"}
                            ]
                        },
                    }
                ]
            },
            ["https://example.com/object"],
        ),
        (
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "results": [
                                    {"title": "One", "url": "https://example.com/1"},
                                    {"title": "Ignore", "url": "ftp://example.com/file"},
                                ]
                            }
                        ),
                    }
                ]
            },
            ["https://example.com/1"],
        ),
        (
            {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            [
                                {"title": "Two", "link": "https://example.com/2"},
                                {"title": "Three", "href": "https://example.com/3"},
                            ]
                        ),
                    }
                ]
            },
            ["https://example.com/2", "https://example.com/3"],
        ),
    ],
)
def test_search_web_normalizes_multiple_tavily_mcp_shapes(payload, expected_urls) -> None:
    results = search_web(
        "ai agents",
        num_results=3,
        mcp_client=FakeSearchClient(payload),
    )

    assert [result.url for result in results] == expected_urls


def test_search_web_raises_meaningful_sanitized_error_when_no_usable_urls(caplog) -> None:
    secret = "tvly-secret-key"
    payload = {
        "content": [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "results": [
                            {
                                "title": "Bad Result",
                                "link": "ftp://example.com/file",
                                "snippet": f"debug https://mcp.tavily.com/mcp/?tavilyApiKey={secret}",
                            }
                        ]
                    }
                ),
            }
        ]
    }
    config = AppConfig(tavily_mcp_auth_token=secret)

    with pytest.raises(RuntimeError) as excinfo:
        search_web(
            "ai agents",
            num_results=3,
            config=config,
            mcp_client=FakeSearchClient(payload),
        )

    assert "Tavily search succeeded but returned no usable HTTP/HTTPS results." in str(excinfo.value)
    assert '"candidate_item_count": 1' in str(excinfo.value)
    assert '"extraction_path": "content[0].text(json)"' in str(excinfo.value)
    assert secret not in str(excinfo.value)
    assert secret not in caplog.text


def test_coerce_tool_payload_preserves_structured_and_content_results() -> None:
    payload = _coerce_tool_payload(
        FakeToolResult(
            structured_content={"results": [{"title": "One", "url": "https://example.com/1"}]},
            content=[
                FakeContentBlock(
                    {
                        "type": "text",
                        "text": "Search completed successfully.",
                    }
                )
            ],
        )
    )

    assert payload["structuredContent"]["results"][0]["url"] == "https://example.com/1"
    assert payload["content"][0]["text"] == "Search completed successfully."


def test_coerce_tool_names_reads_list_tools_response_objects() -> None:
    tool_names = _coerce_tool_names(
        FakeListToolsResult(
            tools=[
                {"name": "tavily_search"},
                {"name": "tavily_extract"},
            ]
        )
    )

    assert tool_names == ["tavily_extract", "tavily_search"]


def test_search_web_surfaces_tavily_tool_error_from_text_content(caplog) -> None:
    payload = {
        "isError": True,
        "content": [
            {
                "type": "text",
                "text": "Invalid arguments: missing required field 'query'",
            }
        ],
    }

    with pytest.raises(RuntimeError) as excinfo:
        search_web("ai agents", num_results=3, mcp_client=FakeSearchClient(payload))

    assert (
        str(excinfo.value)
        == "Tavily MCP search tool returned an error: Invalid arguments: missing required field 'query'"
    )
    assert '"error_extraction_path": "content[0].text"' in caplog.text


def test_search_web_surfaces_tavily_tool_error_from_json_content() -> None:
    payload = {
        "isError": True,
        "content": [
            {
                "type": "json",
                "json": {
                    "error": {
                        "message": "Authentication failed: invalid Tavily API key.",
                    }
                },
            }
        ],
    }

    with pytest.raises(RuntimeError) as excinfo:
        search_web("ai agents", num_results=3, mcp_client=FakeSearchClient(payload))

    assert (
        str(excinfo.value)
        == "Tavily MCP search tool returned an error: Authentication failed: invalid Tavily API key."
    )


def test_search_web_raises_unexpected_schema_error_for_non_result_payload() -> None:
    payload = {
        "content": [
            {
                "type": "text",
                "text": "Search completed successfully.",
            }
        ]
    }

    with pytest.raises(RuntimeError) as excinfo:
        search_web("ai agents", num_results=3, mcp_client=FakeSearchClient(payload))

    assert "Tavily search returned an unexpected payload shape." in str(excinfo.value)


def test_discover_tavily_tools_uses_mocked_remote_server(monkeypatch, tmp_path) -> None:
    config = AppConfig(
        tavily_mcp_server_url="https://mcp.tavily.com/mcp/",
        tavily_mcp_auth_token="tvly-test",
        email_mcp_server_command="py -3 mcp_servers/email_server.py",
        outputs_dir=tmp_path,
    )
    client = MCPToolClient(config)

    async def fake_list_remote_tools(self, *, server_url: str, tool_role: str):
        return ["tavily_search", "tavily_extract"]

    monkeypatch.setattr(MCPToolClient, "_list_remote_tools", fake_list_remote_tools)

    assert client.discover_tavily_tools() == ["tavily_extract", "tavily_search"]


def test_mcp_client_uses_exact_discovered_tool_names(monkeypatch, tmp_path) -> None:
    config = AppConfig(
        tavily_mcp_server_url="https://mcp.tavily.com/mcp/",
        tavily_mcp_auth_token="tvly-test",
        search_tool_name="tavily_search",
        extract_tool_name="tavily_extract",
        email_mcp_server_command="py -3 mcp_servers/email_server.py",
        outputs_dir=tmp_path,
    )
    client = MCPToolClient(config)
    calls: list[dict[str, object]] = []

    async def fake_list_remote_tools(self, *, server_url: str, tool_role: str):
        return ["tavily_search", "tavily_extract"]

    async def fake_remote_tool(self, *, server_url: str, tool_name: str, arguments: dict, tool_role: str):
        calls.append(
            {
                "transport": "remote",
                "server_url": server_url,
                "tool_name": tool_name,
                "arguments": arguments,
                "tool_role": tool_role,
            }
        )
        if tool_role == "extract":
            return {
                "results": [
                    {
                        "url": arguments["urls"][0],
                        "raw_content": "Relevant extracted text from Tavily.",
                        "title": "Extracted Title",
                    }
                ]
            }
        return {
            "structuredContent": {
                "results": [
                    {"title": "Article", "url": "https://example.com/article", "rank": 1}
                ]
            }
        }

    monkeypatch.setattr(MCPToolClient, "_list_remote_tools", fake_list_remote_tools)
    monkeypatch.setattr(MCPToolClient, "_call_remote_tool", fake_remote_tool)

    results = client.call_search_tool("ai agents", 3)
    page = fetch_page_content(
        "https://example.com/article",
        query="ai agents",
        fallback_title="Fallback Title",
        config=config,
        mcp_client=client,
    )

    assert calls[0]["tool_name"] == "tavily_search"
    assert calls[0]["arguments"]["query"] == "ai agents"
    assert calls[0]["arguments"]["include_raw_content"] is True
    assert calls[1]["tool_name"] == "tavily_extract"
    assert calls[1]["arguments"] == {"urls": ["https://example.com/article"]}
    assert page.retrieval_ok is True
    assert results["structuredContent"]["results"][0]["url"] == "https://example.com/article"


def test_mcp_client_resolves_hyphenated_tavily_aliases(monkeypatch, tmp_path) -> None:
    config = AppConfig(
        tavily_mcp_server_url="https://mcp.tavily.com/mcp/",
        tavily_mcp_auth_token="tvly-test",
        search_tool_name="tavily-search",
        extract_tool_name="tavily-extract",
        outputs_dir=tmp_path,
    )
    client = MCPToolClient(config)
    calls: list[str] = []

    async def fake_list_remote_tools(self, *, server_url: str, tool_role: str):
        return ["tavily_search", "tavily_extract"]

    async def fake_remote_tool(self, *, server_url: str, tool_name: str, arguments: dict, tool_role: str):
        calls.append(tool_name)
        return {"results": []}

    monkeypatch.setattr(MCPToolClient, "_list_remote_tools", fake_list_remote_tools)
    monkeypatch.setattr(MCPToolClient, "_call_remote_tool", fake_remote_tool)

    client.call_search_tool("ai agents", 3)
    client.call_extract_tool("https://example.com/article")

    assert calls == ["tavily_search", "tavily_extract"]


def test_fetch_page_content_accepts_successful_extract_response() -> None:
    client = FakeExtractClient(
        {
            "structuredContent": {
                "results": [
                    {
                        "url": "https://example.com/article/",
                        "title": "Article",
                        "raw_content": "This is a sufficiently detailed extracted article body for testing.",
                    }
                ],
                "failed_results": [],
            }
        }
    )

    page = fetch_page_content(
        "https://example.com/article",
        fallback_title="Fallback",
        mcp_client=client,
    )

    assert client.calls == [{"urls": "https://example.com/article", "query": None}]
    assert page.retrieval_ok is True
    assert page.title == "Article"
    assert "sufficiently detailed extracted article body" in page.extracted_text


def test_fetch_page_content_uses_failed_results_warning() -> None:
    client = FakeExtractClient(
        {
            "results": [],
            "failed_results": [
                {
                    "url": "https://example.com/article",
                    "error": "Blocked by the target site.",
                }
            ],
        }
    )

    page = fetch_page_content(
        "https://example.com/article",
        fallback_title="Fallback",
        mcp_client=client,
    )

    assert page.retrieval_ok is False
    assert page.warning == "Extraction failed for https://example.com/article: Blocked by the target site."


def test_fetch_page_content_falls_back_to_search_raw_content() -> None:
    client = FakeExtractClient(
        {
            "results": [],
            "failed_results": [
                {
                    "url": "https://example.com/article",
                    "error": "Dynamic page could not be rendered.",
                }
            ],
        }
    )

    page = fetch_page_content(
        "https://example.com/article",
        fallback_title="Fallback",
        search_raw_content="Search result raw content is available here and long enough to use as a fallback.",
        mcp_client=client,
    )

    assert page.retrieval_ok is True
    assert page.warning == "Used Tavily search raw content fallback for source: https://example.com/article."
    assert "long enough to use as a fallback" in page.extracted_text


def test_mcp_client_invalid_tavily_tool_name_fails_with_available_tools(monkeypatch, tmp_path) -> None:
    config = AppConfig(
        tavily_mcp_server_url="https://mcp.tavily.com/mcp/",
        tavily_mcp_auth_token="tvly-test",
        search_tool_name="search",
        outputs_dir=tmp_path,
    )
    client = MCPToolClient(config)

    async def fake_list_remote_tools(self, *, server_url: str, tool_role: str):
        return ["tavily_search", "tavily_extract"]

    monkeypatch.setattr(MCPToolClient, "_list_remote_tools", fake_list_remote_tools)

    with pytest.raises(RuntimeError) as excinfo:
        client.call_search_tool("ai agents", 3)

    assert (
        str(excinfo.value)
        == "Configured search tool 'search' not found. Available tools: tavily_extract, tavily_search"
    )


def test_artifact_serialization_redacts_tavily_secret(tmp_path) -> None:
    secret = "tvly-secret-key"
    config = AppConfig(outputs_dir=tmp_path, tavily_mcp_auth_token=secret)
    result = AgentRunResult(
        success=False,
        user_message="Find AI news",
        warnings=[],
        errors=[f"Remote MCP failed at https://mcp.tavily.com/mcp/?tavilyApiKey={secret}"],
        artifact_paths={},
        events=[],
    )

    artifact_paths = save_run_artifacts(
        result,
        config=config,
        email_body=f"Debug URL: https://mcp.tavily.com/mcp/?tavilyApiKey={secret}",
    )

    run_json = (tmp_path / "latest_run.json").read_text(encoding="utf-8")
    email_txt = (tmp_path / "latest_email.txt").read_text(encoding="utf-8")

    assert artifact_paths["run_json"].endswith("latest_run.json")
    assert secret not in run_json
    assert secret not in email_txt
    assert "***REDACTED***" in run_json


def test_configure_logging_clamps_noisy_third_party_loggers_to_warning() -> None:
    configure_logging(AppConfig(log_level="DEBUG"))

    assert logging.getLogger("httpx").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("httpcore").getEffectiveLevel() == logging.WARNING
    assert logging.getLogger("mcp").getEffectiveLevel() == logging.WARNING
    assert (
        logging.getLogger("mcp.client.streamable_http").getEffectiveLevel()
        == logging.WARNING
    )
