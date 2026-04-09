"""Thin FastAPI transport over the shared agent core."""

from collections.abc import AsyncIterator
import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.agent import run_agent, run_agent_stream
from src.config import get_app_config
from src.models import AgentEvent, RunAgentApiRequest, RunAgentApiResponse
from src.utils.logging import configure_logging
from src.utils.sse import build_sse_response, iter_events_in_thread


config = get_app_config()
configure_logging(config)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Research Agent",
    version="0.1.0",
    description="Natural-language research agent with CLI/API interfaces and SSE progress streaming.",
)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""

    return {"status": "ok"}


@app.post("/run-agent", response_model=RunAgentApiResponse)
def run_agent_endpoint(request: RunAgentApiRequest):
    """Execute one agent run and return the final structured result."""

    try:
        result = run_agent(request.user_message, dry_run=request.dry_run, config=config)
        payload = result.model_dump(mode="json")
        if result.success:
            return payload
        return JSONResponse(status_code=500, content=payload)
    except Exception as exc:
        logger.exception("Unhandled /run-agent failure.")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "user_message": request.user_message,
                "warnings": [],
                "errors": [str(exc)],
                "artifact_paths": {},
                "events": [],
                "parsed_request": None,
                "selected_results": [],
                "final_summary": None,
                "email_result": None,
            },
        )


@app.post("/run-agent/stream")
def run_agent_stream_endpoint(request: RunAgentApiRequest):
    """Stream structured progress events over SSE."""

    async def event_stream() -> AsyncIterator[AgentEvent]:
        async for event in iter_events_in_thread(
            run_agent_stream(
                request.user_message,
                dry_run=request.dry_run,
                config=config,
            )
        ):
            yield event

    return build_sse_response(event_stream())
