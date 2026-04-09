# AI Research Email Agent

A lightweight Python agent that accepts a natural-language request, searches the web through Tavily's Remote MCP server, extracts content from the top results through Tavily MCP, synthesizes a concise summary, and sends the result through a local email MCP server.

The architecture remains intentionally modular:

- core orchestration stays in the app
- search and extraction are MCP tool calls to Tavily Remote MCP
- email delivery is an MCP tool call to a local stdio server in this repo
- CLI and FastAPI both consume the same core `run_agent` / `run_agent_stream` interfaces
- SSE progress events remain unchanged in spirit and are ready for a future React UI

## Architecture

```text
project_root/
  README.md
  requirements.txt
  .env.example
  main.py
  api.py
  mcp_servers/
    __init__.py
    email_server.py
  src/
    __init__.py
    config.py
    models.py
    agent.py
    planner.py
    mcp_client.py
    events.py
    actions/
      __init__.py
      search.py
      fetch.py
      summarize.py
      synthesize.py
      emailer.py
    interfaces/
      __init__.py
      cli.py
      api.py
    utils/
      __init__.py
      files.py
      llm.py
      logging.py
      sse.py
      text.py
      urls.py
  outputs/
  tests/
    test_agent_flow.py
    test_api.py
    test_email_server.py
    test_events.py
    test_formatting.py
    test_mcp_client_integration.py
    test_models.py
```

## Why This Mixed MCP Setup Exists

The app already used MCP as its tool boundary, so the smallest correct change was:

- keep the app as the MCP client/orchestrator
- use Tavily Remote MCP for web search and content extraction
- add one local Python MCP server for SMTP email sending

This avoids rewriting the core pipeline while making the project actually runnable with real MCP-backed integrations.

## Separation of Concerns

- `src/agent.py` orchestrates the typed workflow
- `src/actions/search.py` normalizes Tavily search results
- `src/actions/fetch.py` extracts page content through Tavily MCP
- `src/actions/emailer.py` sends via the local email MCP server
- `src/mcp_client.py` handles mixed MCP transports:
  - remote Streamable HTTP for Tavily
  - local stdio for email
- `src/interfaces/cli.py` and `src/interfaces/api.py` stay thin
- `mcp_servers/email_server.py` exposes `send_email` over stdio

The core entrypoints are still:

- `run_agent(user_message: str, dry_run: bool = False) -> AgentRunResult`
- `run_agent_stream(user_message: str, dry_run: bool = False) -> Iterator[AgentEvent]`

## GAME

**Goals**

- accept natural-language requests
- use working MCP-backed search/extract/email tools
- summarize faithfully with source attribution
- support both CLI and API
- stream structured progress throughout execution

**Actions**

The agent is still a narrow typed pipeline:

- `parse_user_request`
- `search_web`
- `select_top_results`
- `fetch_page_content`
- `summarize_source`
- `synthesize_final_summary`
- `format_email`
- `send_email`
- `run_agent`
- `run_agent_stream`

**Memory**

Run-scoped memory remains in `AgentRunState`: parsed request, selected results, extracted content, summaries, email result, warnings/errors, artifacts, and event history.

**Environment**

The environment is now explicitly mixed:

- Tavily Remote MCP over HTTP for search and extract
- local FastMCP stdio server for email
- local CLI runtime
- FastAPI runtime with SSE streaming
- future browser/React client consuming the SSE endpoint

## MATE

**Model Choice**

- LLM usage is still limited to request parsing, per-source summarization, and final synthesis.
- Search, extraction, and email sending are explicit tool calls.

**Action Specificity**

- search is one Tavily MCP call
- extract is one Tavily MCP call per selected URL
- email is one local MCP tool call

**Token Efficiency**

- use search first
- select top 3 results
- extract only those selected URLs
- pass extracted text into per-source summarization
- synthesize from source summaries instead of raw full documents

**Environment Safety**

- dry-run mode skips actual email delivery entirely
- Tavily extraction failures are returned as structured warnings
- SMTP errors become structured email results, not silent failures
- logs for the email MCP server go to stderr only, keeping stdout clean for MCP protocol traffic

## MCP Integration

### Tavily Remote MCP

The app connects to Tavily Remote MCP using Streamable HTTP transport through the official MCP Python SDK.

Documented Tavily references used for this integration:

- Tavily docs: [Tavily MCP Server](https://docs.tavily.com/documentation/mcp)
- Tavily GitHub: [tavily-ai/tavily-mcp](https://github.com/tavily-ai/tavily-mcp)

The implementation uses the documented remote URL pattern:

```text
https://mcp.tavily.com/mcp/?tavilyApiKey=<your-api-key>
```

Default tool names used by the app:

- `tavily_search`
- `tavily_extract`

Before the app calls Tavily, it now discovers the server's available tools and validates the configured names. Resolution order is:

1. exact match
2. conservative alias match for common hyphen-to-underscore differences

For example:

- `tavily-search` resolves to `tavily_search` when that alias is the only matching discovered tool
- `tavily-extract` resolves to `tavily_extract` when that alias is the only matching discovered tool

If a configured tool name still does not exist, the app fails clearly and includes the discovered tool names in the error message.

The app calls Tavily through the MCP client layer, not through Tavily's direct SDK in the core orchestration path.

### Local Email MCP Server

The repo now includes:

- `mcp_servers/email_server.py`

It is a local FastMCP stdio server exposing:

- `send_email(to: str, subject: str, body: str)`

The tool sends plaintext email through SMTP and returns a structured result:

```json
{
  "attempted": true,
  "sent": true,
  "recipient_email": "reader@example.com",
  "subject": "Research summary: AI agents",
  "provider_message": "Email sent via SMTP host smtp.example.com."
}
```

## Tavily Search and Extraction Flow

The workflow is now:

1. parse the user request
2. discover Tavily MCP tools and resolve the configured search tool name
3. call `tavily_search` through MCP
4. normalize Tavily search results into `SearchResult`
5. select the top 3 results
6. discover Tavily MCP tools and resolve the configured extract tool name
7. call `tavily_extract` through MCP for each selected URL
8. normalize extracted content into `PageContent`
9. summarize and synthesize
10. send through the local email MCP server unless dry-run is enabled

This keeps the app layer provider-agnostic where it matters: actions still expose clear contracts, while the MCP client handles transport and provider specifics.

## Progress Streaming

Progress streaming still uses `AgentEvent` and works across:

- request parsing
- Tavily search start/completion
- Tavily extraction start/completion per source
- per-source summarization
- synthesis
- email start/completion
- artifact save
- final success/failure

`POST /run-agent/stream` returns SSE frames with:

- `event: <event_type>`
- `data: <AgentEvent JSON>`

That remains frontend-friendly for a future React UI that only needs server-to-client progress updates.

## Environment Variables

Copy `.env.example` to `.env` and fill in the values.

```env
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
DEFAULT_RECIPIENT_EMAIL=

TAVILY_MCP_SERVER_URL=https://mcp.tavily.com/mcp/
TAVILY_MCP_AUTH_TOKEN=
SEARCH_TOOL_NAME=tavily_search
EXTRACT_TOOL_NAME=tavily_extract

SEARCH_MCP_SERVER_COMMAND=

EMAIL_MCP_SERVER_COMMAND=py -3 mcp_servers/email_server.py
EMAIL_TOOL_NAME=send_email

SMTP_HOST=
SMTP_PORT=587
SMTP_USERNAME=
SMTP_PASSWORD=
SMTP_FROM_EMAIL=
SMTP_USE_TLS=true

REQUEST_TIMEOUT_SECONDS=20
MAX_SOURCE_CHARS=12000
MAX_SUMMARY_INPUT_CHARS=8000
LOG_LEVEL=INFO
```

### Notes

- `TAVILY_MCP_SERVER_URL` should usually be `https://mcp.tavily.com/mcp/`
- if `TAVILY_MCP_AUTH_TOKEN` is set, the client appends `?tavilyApiKey=...` when needed
- the client discovers Tavily tool names before use, so common legacy names like `tavily-search` and `tavily-extract` resolve automatically when the server exposes `tavily_search` and `tavily_extract`
- `SEARCH_MCP_SERVER_COMMAND` is retained only as a legacy/local fallback
- `EMAIL_MCP_SERVER_COMMAND` should point to the local email server command that works on your machine

## Setup

### Windows

```bash
py -3 -m venv .venv
.venv\Scripts\activate
py -3 -m pip install -r requirements.txt
copy .env.example .env
```

### macOS / Linux

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Then fill in:

- OpenAI key
- Tavily key
- default recipient email
- SMTP settings

## Running the Local Email MCP Server Manually

From the repository root:

### Windows

```bash
py -3 mcp_servers/email_server.py
```

### macOS / Linux

```bash
python mcp_servers/email_server.py
```

This is mostly useful for debugging. In normal app usage, the main app launches it via `EMAIL_MCP_SERVER_COMMAND`.

## Run the CLI

### Windows

```bash
py -3 main.py "Find recent advancements in AI agents for software engineering and email me a summary"
```

```bash
py -3 main.py --message "Search for recent updates in multimodal robotics, summarize the top 3 results, but don't email it yet" --dry-run
```

### macOS / Linux

```bash
python main.py "Find recent advancements in AI agents for software engineering and email me a summary"
```

## Run FastAPI

```bash
uvicorn api:app --reload
```

Endpoints:

- `GET /health`
- `POST /run-agent`
- `POST /run-agent/stream`

## Example API Request

```bash
curl -X POST http://127.0.0.1:8000/run-agent ^
  -H "Content-Type: application/json" ^
  -d "{\"user_message\":\"Look up the latest updates in retrieval-augmented generation and send me the top findings\",\"dry_run\":false}"
```

## Example SSE Output

```text
event: search_started
data: {"event_type":"search_started","step":"search_web","message":"Searching the web for 'retrieval-augmented generation'.","progress_percent":20,"timestamp":"...","data":{"search_topic":"retrieval-augmented generation","requested_results":3}}

event: fetch_completed
data: {"event_type":"fetch_completed","step":"fetch_source","message":"Fetched source 1/3.","progress_percent":35,"timestamp":"...","data":{"source_index":1,"source_count":3,"page_content":{...}}}

event: run_completed
data: {"event_type":"run_completed","step":"complete","message":"Agent run completed successfully.","progress_percent":100,"timestamp":"...","data":{"result":{...}}}
```

## Dry-Run Mode

Dry-run mode:

- still parses
- still searches through Tavily MCP
- still extracts content through Tavily MCP
- still summarizes and synthesizes
- does not call the email MCP tool
- writes:
  - `outputs/latest_email.txt`
  - `outputs/latest_run.json`

If the user explicitly says not to email, the app also skips sending and still writes the local artifacts.

## Testing

Run:

```bash
py -3 -m pytest -q
```

The tests:

- do not call live Tavily services
- do not send real email
- mock remote Tavily MCP interactions
- mock local stdio email MCP interactions
- verify non-streaming and streaming agent flows
- verify the FastAPI endpoints
- verify the SMTP email server logic

## Limitations

- The Tavily MCP tool payloads are normalized based on current documented behavior and typical response shapes.
- The client defaults to Tavily tool names `tavily_search` and `tavily_extract`, then validates them against the discovered MCP tool list before calling Tavily.
- SMTP support is intentionally simple and plaintext-first.
- The email MCP server uses STARTTLS when `SMTP_USE_TLS=true`; if you need a different SMTP mode, extend the local server configuration.
- The API is unauthenticated and intended as an MVP backend.

## Future Improvements

- add auth and rate limiting to the FastAPI layer
- add persistent run history
- add optional richer Tavily parameters per request
- add HTML email formatting
- add React UI consuming `/run-agent/stream`
- add optional integration tests behind env flags
