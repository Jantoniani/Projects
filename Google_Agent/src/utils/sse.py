"""SSE helpers for adapting sync AgentEvent generators to FastAPI responses."""

from collections.abc import AsyncIterator, Iterator
import asyncio

from fastapi.responses import StreamingResponse

from src.models import AgentEvent

try:
    from sse_starlette.sse import EventSourceResponse
except Exception:  # pragma: no cover - fallback path only used when dependency is missing.
    EventSourceResponse = None


_SENTINEL = object()


def _next_event(iterator: Iterator[AgentEvent]) -> AgentEvent | object:
    return next(iterator, _SENTINEL)


async def iter_events_in_thread(iterator: Iterator[AgentEvent]) -> AsyncIterator[AgentEvent]:
    """Consume a blocking AgentEvent iterator without blocking the event loop."""

    while True:
        event = await asyncio.to_thread(_next_event, iterator)
        if event is _SENTINEL:
            break
        yield event


def build_sse_response(event_stream: AsyncIterator[AgentEvent]):
    """Create an SSE response from an async AgentEvent stream."""

    if EventSourceResponse is not None:

        async def _starlette_stream() -> AsyncIterator[dict[str, str]]:
            async for event in event_stream:
                yield {"event": event.event_type, "data": event.model_dump_json()}

        return EventSourceResponse(_starlette_stream())

    async def _fallback_stream() -> AsyncIterator[str]:
        async for event in event_stream:
            yield f"event: {event.event_type}\ndata: {event.model_dump_json()}\n\n"

    return StreamingResponse(_fallback_stream(), media_type="text/event-stream")
