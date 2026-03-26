# Triggered AI Digest Agent

This project is a Python agent that:

1. searches Google for the latest AI advancements
2. summarizes those developments with sources
3. emails the digest to you

It is implemented as a triggered LangGraph workflow and follows the GAME design captured in [GAME.md](./GAME.md).

## Why LangGraph

LangGraph is the best fit here because the workflow is explicit and repeatable rather than open-ended. The graph keeps the run state visible and controlled, which maps cleanly to GAME:

- Goals are captured in the run context
- Actions are represented as graph nodes
- Memory is the per-run graph state
- Environment is expressed through tools and configuration

LangChain's official docs describe LangGraph as the lower-level orchestration layer for stateful workflows and agents, which is exactly what this triggered pipeline needs:

- [LangGraph Overview](https://docs.langchain.com/oss/python/langgraph/overview)
- [Workflows And Agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)
- [Choosing LangGraph APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis)

## Architecture

- Agent framework: LangGraph
- LLM integration: `langchain-openai`
- Google search: SerpAPI
- Source extraction: `httpx` + `beautifulsoup4`
- Email delivery: Python `smtplib`
- Trigger mode: command line

## Project Layout

- Package config: [pyproject.toml](./pyproject.toml)
- Agent entrypoint: [src/ai_digest_agent/cli.py](./src/ai_digest_agent/cli.py)
- LangGraph workflow: [src/ai_digest_agent/workflow.py](./src/ai_digest_agent/workflow.py)
- Data models: [src/ai_digest_agent/models.py](./src/ai_digest_agent/models.py)
- Settings loader: [src/ai_digest_agent/config.py](./src/ai_digest_agent/config.py)
- Environment template: [.env.example](./.env.example)

## Setup

### 1. Create a virtual environment

Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 2. Install dependencies

```bash
pip install -e .
```

### 3. Configure environment variables

Copy [.env.example](./.env.example) to `.env` and set:

- `SERPAPI_API_KEY`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`
- `AI_DIGEST_TO_EMAIL`
- `SMTP_*`

## Run The Agent

Dry run first:

```bash
python -m ai_digest_agent run --dry-run --print-email
```

Send the email:

```bash
python -m ai_digest_agent run
```

Custom query:

```bash
python -m ai_digest_agent run \
  --query "latest artificial intelligence advancements" \
  --max-results 8
```

Override recipient:

```bash
python -m ai_digest_agent run --recipient you@example.com
```

Return JSON output:

```bash
python -m ai_digest_agent run --dry-run --json
```

## GAME To Code Mapping

- Goal initialization: `initialize_game_context`
- Google search: `search_google`
- Summarization with sources: `summarize_updates`
- Email delivery: `dispatch_email`
- Episodic memory: `AgentState`

## Notes

- The workflow uses SerpAPI instead of scraping Google directly because direct Google scraping is brittle and often blocked.
- This version is intentionally command-line triggered and does not include scheduling.
