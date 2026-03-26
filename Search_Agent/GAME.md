# GAME Design For The Triggered AI Digest Agent

## Goals

1. Search Google for the latest advancements in Artificial Intelligence when the workflow is manually triggered.
2. Summarize the most meaningful developments into a concise digest with source attribution.
3. Send the digest to the configured recipient by email.

## Actions

1. Initialize a run-scoped GAME context inside the agent state.
2. Search Google via SerpAPI for recent AI developments.
3. Fetch lightweight article context from the returned sources.
4. Use an LLM to synthesize the results into a structured digest.
5. Render the digest into plain text and HTML email bodies.
6. Send the email through SMTP, or return a dry-run preview.

## Memory

- Memory is episodic only.
- The LangGraph state for a single invocation acts as short-term working memory.
- Stored during a run:
  - query and trigger metadata
  - search results
  - fetched source excerpts
  - structured summary draft
  - rendered email payload
- No persistence or cross-session memory is required.

## Environment

- Google search through SerpAPI using the Google engine
- HTTP access for reading source pages
- OpenAI-compatible chat model for summarization
- SMTP server access for email delivery
- Command-line trigger from Git Bash or any shell with Python available

## Framework Choice

- The implementation uses LangGraph as the agent framework.
- This workflow is a better fit for an explicit state graph than for an open-ended agent loop because the path is predetermined:
  - search
  - gather context
  - summarize
  - email

## LangGraph Node Mapping

1. `initialize_game_context`
2. `search_google`
3. `fetch_source_context`
4. `summarize_updates`
5. `render_email`
6. `dispatch_email`

## Trigger Model

- This agent is trigger-based, not scheduled.
- The supported trigger in this version is command-line execution.
- A future webhook trigger can be added without changing the GAME structure because the graph already treats the run as a single triggered session.

## Decision Policy

- Prefer concrete, recent, high-signal developments:
  - model launches
  - notable research papers
  - benchmark jumps
  - product releases
  - major platform updates
  - policy or partnership changes with direct AI impact
- Prefer reputable and primary sources where possible.
- Merge duplicate coverage of the same event into a single highlight.
- Fall back to the search snippet if page extraction fails.

## Success Criteria

- At least one relevant result is found.
- The summary includes clear highlights and traceable sources.
- The run either sends an email successfully or returns a dry-run preview.
