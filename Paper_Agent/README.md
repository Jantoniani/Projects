# AI Research Agent

`ai_research_agent` is a local Python CLI agent that searches recent AI papers from free academic sources, ranks the most meaningful results, summarizes the top papers, and writes a digest to disk as Markdown or JSON.

The MVP is designed to run from the command line today while staying easy to extend later for scheduling, email delivery, new sources, or an API wrapper.

## GAME Framework

This project uses the GAME design framework explicitly:

- Goals
  - Defined in `ai_research_agent/agent/goals.py`
  - Encodes the primary goal, sub-goals, constraints, and transparent ranking formula
- Actions
  - Implemented in `ai_research_agent/agent/actions.py`
  - Covers searching, normalization, deduplication, filtering, scoring, summarization, classification, report generation, and persistence hooks
- Memory
  - Implemented in `ai_research_agent/agent/memory.py` with SQLite persistence in `ai_research_agent/storage/sqlite_store.py`
  - Tracks seen papers, surfaced papers, prior runs, planner notes, and working-memory rejection reasons
- Environment
  - Implemented in `ai_research_agent/agent/environment.py`
  - Encapsulates source clients, the OpenAI-backed LLM layer, storage, and output writers

## Features

- Searches recent papers from:
  - arXiv
  - OpenAlex
- Normalizes results into a shared `Paper` dataclass
- Deduplicates across sources
- Filters by recency and AI relevance
- Avoids resurfacing previously sent papers unless overridden
- Uses a transparent weighted scoring model:
  - relevance
  - recency
  - novelty
  - likely significance
- Uses OpenAI for:
  - summarization
  - topic classification
  - optional relevance help on borderline cases
- Falls back gracefully when `OPENAI_API_KEY` is missing
- Writes reports to `reports/` by default with timestamped filenames

## Project Structure

```text
ai_research_agent/
├── agent/
│   ├── actions.py
│   ├── environment.py
│   ├── goals.py
│   ├── memory.py
│   ├── planner.py
│   └── runner.py
├── integrations/
│   ├── arxiv_client.py
│   ├── llm_client.py
│   └── openalex_client.py
├── models/
│   └── paper.py
├── output/
│   ├── file_writer.py
│   ├── json_writer.py
│   └── markdown_writer.py
├── prompts/
│   ├── classify_paper.txt
│   └── summarize_paper.txt
├── storage/
│   ├── json_store.py
│   └── sqlite_store.py
config.py
main.py
tests/
```

## Requirements

- Python 3.11+
- A working internet connection for live paper retrieval
- Optional: an OpenAI API key for higher-quality summaries/classification

## Setup

1. Create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set environment variables as needed.

PowerShell example:

```powershell
$env:OPENAI_API_KEY="your_key_here"
$env:OPENAI_MODEL="gpt-4o-mini"
```

Optional configuration values are documented in [`.env.example`](/C:/Users/jerem/Documents/Paper_Agent/.env.example).

## CLI Usage

Basic usage:

```bash
python main.py
python main.py --topic "LLM agents" --days 7 --max-results 10
python main.py --topic "multimodal AI, reasoning models" --days 3 --output json --save reports/report.json
python main.py --topic "agentic AI" --quiet-progress
```

Supported CLI arguments:

- `--topic`
- `--days`
- `--max-results`
- `--output markdown|json`
- `--save <path>`
- `--include-seen`
- `--force-refresh`
- `--quiet-progress`

Default behavior:

- output format defaults to Markdown
- reports are written to `reports/`
- filenames are timestamped to preserve history
- terminal output shows concise progress updates during the run and then prints the final summary
- use `--quiet-progress` if you want only the final completion summary

## OpenAI Configuration

All OpenAI logic is isolated in [`llm_client.py`](/C:/Users/jerem/Documents/Paper_Agent/ai_research_agent/integrations/llm_client.py).

- Set `OPENAI_API_KEY` to enable LLM summaries/classification
- Set `OPENAI_MODEL` to choose a model
- If the key is missing, the app still runs
- Fallback mode uses deterministic summary and classification heuristics grounded in the metadata and abstract

## Memory Model

Persistent memory is stored in SQLite under `data/agent_state.sqlite3`.

Tracked state includes:

- previously seen paper IDs
- canonical keys for deduplication across sources
- previously surfaced paper IDs
- prior run metadata
- stored preferences

Behavior:

- previously surfaced papers are excluded by default
- `--include-seen` or `--force-refresh` can override that behavior
- reports remain in `reports/`
- internal agent state stays under `data/`

## Planner Behavior

The planner is lightweight and rule-based:

- if the topic is broad or omitted, it uses a general AI advancements search strategy
- if a specific topic is given, it generates focused subqueries
- if too few relevant papers are found, it expands the lookback window and broadens the queries

## Output

The primary user-facing artifact is a saved file on disk.

Markdown reports include:

- title
- run timestamp
- topic/query
- lookback window
- sources searched
- retrieved count
- selected count
- paper-by-paper summaries with links and scores

JSON reports contain the same core fields for downstream automation.

Example outputs live in:

- [`examples/example_digest.md`](/C:/Users/jerem/Documents/Paper_Agent/examples/example_digest.md)
- [`examples/example_digest.json`](/C:/Users/jerem/Documents/Paper_Agent/examples/example_digest.json)

## Adding New Sources

To add a new source:

1. Create a new integration client in `ai_research_agent/integrations/`
2. Normalize results into the shared `Paper` model immediately
3. Register the client in `build_environment()`
4. Call the source from the runner or expose it through `actions.py`
5. Add tests for normalization and error handling

The existing source modules are intentionally independent and easy to test.

## Testing

Run the test suite with:

```bash
pytest
```

The tests cover:

- normalization
- deduplication
- ranking/scoring
- report writing
- memory behavior
- LLM fallback behavior

## Example Terminal Output

```text
[progress] Starting run for topic 'latest AI advancements' with a 7-day lookback window.
[progress] Loading persistent memory.
[progress] Planning search queries.
[progress] Planner: Using a broad AI-advancements search strategy across multiple AI subtopics.
[progress] Searching sources with 4 queries.
[progress] Ranking 6 candidate paper(s).
[progress] Summarizing and classifying 6 selected paper(s) using OpenAI-assisted mode.
[progress] Writing markdown report to reports/2026-03-22_104500_ai_research_digest.md.
[progress] Saving run memory.
[progress] Run completed.
AI Research Agent completed successfully
Topic: latest AI advancements
Retrieved: 41 papers
Selected: 6 papers
Saved report: reports/2026-03-22_104500_ai_research_digest.md
```
