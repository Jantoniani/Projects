"""Helpers for creating and recording structured agent progress events."""

from typing import Any

from src.models import AgentEvent, AgentRunState


def record_event(
    state: AgentRunState,
    event_type: str,
    step: str,
    message: str,
    *,
    progress_percent: int | None = None,
    data: dict[str, Any] | None = None,
) -> AgentEvent:
    """Create an AgentEvent, append it to run state, and return it."""

    event = AgentEvent(
        event_type=event_type,
        step=step,
        message=message,
        progress_percent=progress_percent,
        data=data,
    )
    state.events.append(event)
    return event
