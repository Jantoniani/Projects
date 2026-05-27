# GTM Account Research Agent

This is a small, AI agent for GTM account research utilizing Arize AI for observability. It helps a GTM user decide whether a target account is worth prioritizing for an AI observability and evaluation platform.

The project is intentionally compact: plain Python orchestration, Pydantic models, local JSONL outputs, trace-style logs, and simple local evals. It avoids heavy orchestration frameworks so the agent behavior is easy to inspect, test, trace, and explain.

## What The Agent Does

Given a target account, the agent produces a structured account research brief with:

- ICP fit score and label
- Evidence-backed business signals
- Pain-point hypotheses
- Recommended outreach angle
- Recommended next action
- Confidence score and evidence quality
- Assumptions, risks, unknowns, sources, and trace ID

It saves detailed outputs to files instead of printing full briefs to the terminal by default.

## Why This Use Case

Account research is a good agent use case because it combines retrieval, reasoning, structured output, uncertainty handling, and human decision support. It also maps naturally to observability work: each step can be traced, evaluated, versioned, and later instrumented with Arize or OpenTelemetry.

## What ICP Means

ICP means Ideal Customer Profile. In this project, the default ICP is a company that is building, deploying, or scaling AI/ML/LLM applications and likely needs evals, tracing, monitoring, experimentation, or model quality workflows.

## Default ICP Rubric

The rubric lives in `data/icp_rubric.json` and scores five criteria:

- AI/ML application maturity: 30
- Production complexity: 20
- Observability/evaluation need: 25
- Technical buyer presence: 15
- Commercial fit: 10

Labels:

- High: 75 to 100
- Medium: 45 to 74
- Low: 0 to 44

## GAME Design Choices

Goals:

- Help GTM users prioritize accounts.
- Explain why an account is or is not a good ICP fit.
- Separate evidence-backed claims from assumptions.
- Generate structured outputs that are easy to evaluate and trace.

Actions:

- `load_icp_rubric`
- `gather_company_context`
- `extract_business_signals`
- `score_icp_fit`
- `generate_pain_point_hypotheses`
- `generate_outreach_recommendation`
- `validate_output`
- `save_outputs`
- `run_local_evals`

Memory:

- Local ICP rubric
- Local sample account context
- Prior run outputs in JSONL
- Local eval results
- No autonomous long-term learning

Environment:

- Runs locally in Python
- Uses the OpenAI Python SDK when `OPENAI_API_KEY` is configured
- Uses Tavily only if configured, otherwise deterministic mock context
- Saves outputs and traces locally

## MATE Design Choices

Model Capability:

- Model and temperature are environment-configurable.
- Model calls are centralized in `src/tools.py`.
- The agent falls back to deterministic heuristics when no API key is configured.

Action Specificity:

- Each step is a small, named function.
- Orchestration is in `src/agent.py`, without LangChain or a large framework.

Token Efficiency:

- Search/context is represented as concise source snippets.
- The prompts pass structured snippets and signals, not huge raw pages.
- Model-backed steps are narrow and can be swapped or evaluated independently.

Environment Safety:

- No personal contact enrichment.
- No autonomous sales action.
- Unsupported claims are treated as assumptions or unknowns.
- Secrets are redacted before terminal output, traces, JSONL, evals, or Markdown writes.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS or Linux, activation is usually:

```bash
source .venv/bin/activate
```

## Environment Variables

Copy `.env.example` to `.env` and edit values:

```bash
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
OPENAI_TEMPERATURE=0.2
TAVILY_API_KEY=your_tavily_api_key_here
SEARCH_PROVIDER=mock
ARIZE_API_KEY=your_arize_api_key_here
ARIZE_SPACE_ID=your_arize_space_id_here
ARIZE_PROJECT_NAME=gtm-account-research-agent
ARIZE_TRACING_ENABLED=false
```

`SEARCH_PROVIDER=mock` makes the project runnable without a search API key. To try Tavily, set `SEARCH_PROVIDER=tavily` and provide `TAVILY_API_KEY`.

Placeholder values such as `your_arize_api_key_here`, `none`, `null`, and `changeme` are treated as not configured.

## Secret Handling

The CLI never prints raw API keys. Config status is shown safely:

```text
OPENAI_API_KEY: configured
TAVILY_API_KEY: not configured
SEARCH_PROVIDER: mock
OPENAI_MODEL: gpt-4o
ARIZE_TRACING_ENABLED: false
ARIZE_API_KEY: not configured
ARIZE_SPACE_ID: not configured
ARIZE_PROJECT_NAME: gtm-account-research-agent
```

`src/utils.py` includes:

- `redact_secret`
- `sanitize_for_logging`
- recursive sanitization for strings, dictionaries, lists, exceptions, and Pydantic models

Trace logs, eval results, Markdown briefs, JSONL outputs, and terminal output all pass through sanitization helpers.

## Single-Account Mode

```bash
python -m src.main --company "Acme AI" --website "https://acmeai.com" --segment "B2B SaaS" --notes "Building AI support agents for enterprise customers"
```

Default terminal output is concise:

```text
Account research complete: Acme AI
ICP Fit: High - 86/100
Confidence: 0.82
Markdown brief: outputs/account_briefs/acme_ai.md
JSON output: outputs/agent_runs.jsonl
Trace ID: trace_abc123
Trace log: outputs/traces.jsonl
```

To print the full saved Markdown brief for debugging:

```bash
python -m src.main --company "Acme AI" --notes "Building AI support agents" --print-full
```

## Batch Mode

Run over the included sample dataset:

```bash
python -m src.main --batch data/sample_accounts.jsonl
```

Each row includes:

- `company_name`
- `company_website`
- `segment`
- `user_notes`
- `mock_context`
- `expected_icp_fit_label`
- `expected_reasoning_points`

## Outputs

Detailed outputs are saved to files:

- Structured JSONL: `outputs/agent_runs.jsonl`
- Markdown briefs: `outputs/account_briefs/`
- Trace logs: `outputs/traces.jsonl`
- Eval results: `outputs/eval_results.jsonl`

The terminal stays concise by default because full account briefs can be long, may contain user-provided business context, and are easier to inspect as durable artifacts.

## Markdown Briefs

Each account gets a Markdown brief at:

```text
outputs/account_briefs/{safe_company_name}.md
```

Sections include ICP fit, company summary, key business signals, rationale, pain-point hypotheses, outreach angle, next action, assumptions, risks, sources, and trace ID.

## Structured JSONL

`outputs/agent_runs.jsonl` appends one structured record per account. This is useful for:

- local review
- dataset creation
- eval replay
- later upload into Arize datasets or experiments

## Trace Logs

`src/tracing.py` writes span-like events to `outputs/traces.jsonl`.

The trace hierarchy is:

```text
agent.run
  load_icp_rubric
  gather_company_context
  extract_business_signals
  score_icp_fit
  generate_pain_point_hypotheses
  generate_outreach_recommendation
  validate_output
  save_outputs
  run_local_evals
```

Each span includes:

- `trace_id`
- `span_id`
- `parent_span_id`
- `span_name`
- timing fields
- sanitized input summary
- sanitized output summary
- sanitized error field

## Optional Arize Tracing

Local JSONL traces are always generated. Arize/OpenTelemetry tracing is optional and controlled by environment variables:

```bash
ARIZE_API_KEY=your_arize_api_key_here
ARIZE_SPACE_ID=your_arize_space_id_here
ARIZE_PROJECT_NAME=gtm-account-research-agent
ARIZE_TRACING_ENABLED=false
```

Run with local tracing only:

```bash
ARIZE_TRACING_ENABLED=false python -m src.main --batch data/sample_accounts.jsonl --run-evals
```

Run with Arize tracing enabled:

```bash
ARIZE_TRACING_ENABLED=true python -m src.main --company "Northstar Support AI" --website "https://northstarsupport.ai" --segment "B2B SaaS"
```

When enabled and credentials are configured, `src.tracing.setup_arize_tracing()` registers an Arize OpenTelemetry tracer provider and instruments OpenAI SDK calls through OpenInference. The same major agent steps also create manual OpenTelemetry spans:

- `agent.run`
- `load_icp_rubric`
- `gather_company_context`
- `extract_business_signals`
- `score_icp_fit`
- `generate_pain_point_hypotheses`
- `generate_outreach_recommendation`
- `validate_output`
- `save_outputs`
- `run_local_evals`

If `ARIZE_TRACING_ENABLED=true` but required Arize configuration is missing, the CLI prints a sanitized warning and continues with local JSONL tracing only. API keys and space IDs are never printed.

## Local Evals

Run evals with:

```bash
python -m src.main --batch data/sample_accounts.jsonl --run-evals
```

The evaluator stubs in `src/evals.py` are intentionally simple and inspectable:

- `relevance_eval`
- `evidence_support_eval`
- `actionability_eval`
- `icp_reasoning_eval`
- `hallucination_risk_eval`

They append results to `outputs/eval_results.jsonl`. These are designed to be recreated later as Arize evals.

## Preparing for Arize Experiments

`data/arize_experiment_dataset.jsonl` is a clean experiment dataset derived from the sample accounts. It includes:

- `company_name`
- `company_website`
- `segment`
- `user_notes`
- `expected_icp_fit_label`
- `expected_reasoning_points`

It intentionally excludes `mock_context` so it can be used as an input/expected-output dataset for prompt and model experiments. A typical workflow is to run the same rows with `--prompt-version baseline`, `--prompt-version improved`, and `--prompt-version rubric_scored`, compare local eval results, then recreate the dataset and evaluators in Arize for screenshots, traces, and experiment comparisons.

## Notebook-Friendly Usage

```python
from src.agent import run_account_research
from src.config import AppConfig
from src.models import AccountInput

config = AppConfig.from_env()
result = run_account_research(
    AccountInput(
        company_name="Northstar Support AI",
        company_website="https://northstarsupport.ai",
        segment="B2B SaaS",
        user_notes="Building AI support agents for enterprise customer success teams.",
    ),
    config=config,
    should_run_evals=True,
)

result.output
```

## Arize And OpenTelemetry Next Steps

The current tracing structure now supports both local JSONL traces and optional Arize/OpenTelemetry export. Natural next steps:

- Confirm traces arrive in the selected Arize project.
- Upload `data/arize_experiment_dataset.jsonl` as an Arize dataset.
- Convert local evals into Arize evaluators.
- Compare `baseline` and `improved` prompt versions.
- Try `rubric_scored` when you want explicit weighted ICP criterion scores in the output.
- Run model experiments by changing `OPENAI_MODEL`.
- Add evals for citation quality, rubric calibration, and unsupported-claim detection.

## Future Improvements

- Better web search provider abstraction
- Optional source cache with TTL
- Stronger structured output parsing from model calls
- Unit tests for scoring and secret redaction
- Human review workflow for rubric edits
- Minimal Streamlit UI after the CLI and eval loop are stable
