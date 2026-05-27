from __future__ import annotations

import time
import uuid
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.models import TraceEvent
from src.utils import safe_error_message, sanitize_for_logging, write_jsonl


OTEL_TRACER_NAME = "gtm-account-research-agent"
_OTEL_ENABLED = False
_OTEL_SETUP_ATTEMPTED = False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_trace_id() -> str:
    return f"trace_{uuid.uuid4().hex[:12]}"


def create_span_id() -> str:
    return f"span_{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class ArizeTracingStatus:
    requested: bool
    enabled: bool
    warning: str | None = None


def setup_arize_tracing(config: Any) -> ArizeTracingStatus:
    """Optionally configure Arize/OpenTelemetry tracing.

    This function is intentionally lazy: if tracing is disabled, no OpenTelemetry
    packages are imported and the app behaves as a local-only tracer.
    """
    global _OTEL_ENABLED, _OTEL_SETUP_ATTEMPTED

    if not getattr(config, "arize_tracing_enabled", False):
        return ArizeTracingStatus(requested=False, enabled=False)

    if _OTEL_ENABLED:
        return ArizeTracingStatus(requested=True, enabled=True)

    if _OTEL_SETUP_ATTEMPTED:
        return ArizeTracingStatus(
            requested=True,
            enabled=False,
            warning="Arize tracing setup was already attempted and is not active; continuing with local JSONL tracing only.",
        )

    _OTEL_SETUP_ATTEMPTED = True

    missing = []
    if not getattr(config, "arize_api_key", None):
        missing.append("ARIZE_API_KEY")
    if not getattr(config, "arize_space_id", None):
        missing.append("ARIZE_SPACE_ID")

    if missing:
        return ArizeTracingStatus(
            requested=True,
            enabled=False,
            warning=(
                "Arize tracing requested but required configuration is missing "
                f"({', '.join(missing)}); continuing with local JSONL tracing only."
            ),
        )

    try:
        from arize.otel import register
        from openinference.instrumentation.openai import OpenAIInstrumentor

        tracer_provider = register(
            space_id=config.arize_space_id,
            api_key=config.arize_api_key,
            project_name=config.arize_project_name,
        )
        OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
        _OTEL_ENABLED = True
        return ArizeTracingStatus(requested=True, enabled=True)
    except Exception as exc:
        return ArizeTracingStatus(
            requested=True,
            enabled=False,
            warning=(
                "Arize tracing setup failed; continuing with local JSONL tracing only. "
                f"Reason: {safe_error_message(exc)}"
            ),
        )


def _json_attribute(value: Any, max_length: int = 1200) -> str:
    import json

    try:
        text = json.dumps(sanitize_for_logging(value), ensure_ascii=False, default=str)
    except TypeError:
        text = str(sanitize_for_logging(value))
    if len(text) > max_length:
        return f"{text[:max_length]}..."
    return text


def _otel_span_context(span_name: str, handle: "SpanHandle"):
    if not _OTEL_ENABLED:
        return nullcontext(None)

    try:
        from opentelemetry import trace as trace_api

        tracer = trace_api.get_tracer(OTEL_TRACER_NAME)
        return tracer.start_as_current_span(span_name)
    except Exception:
        return nullcontext(None)


def _set_otel_attribute(span: Any, key: str, value: Any) -> None:
    if span is None:
        return
    try:
        span.set_attribute(key, value)
    except Exception:
        return


@dataclass
class SpanHandle:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    span_name: str
    inputs_summary: Any | None
    outputs_summary: Any | None = None
    error: Any | None = None
    _start_time: str = field(default_factory=utc_now_iso)
    _start_perf: float = field(default_factory=time.perf_counter)

    def set_outputs(self, outputs_summary: Any) -> None:
        self.outputs_summary = outputs_summary

    def set_error(self, error: Any) -> None:
        self.error = error


class Tracer:
    def __init__(self, trace_id: str, trace_path: str | Path) -> None:
        self.trace_id = trace_id
        self.trace_path = Path(trace_path)

    @contextmanager
    def span(
        self,
        span_name: str,
        inputs_summary: Any | None = None,
        parent_span_id: str | None = None,
    ) -> Iterator[SpanHandle]:
        handle = SpanHandle(
            trace_id=self.trace_id,
            span_id=create_span_id(),
            parent_span_id=parent_span_id,
            span_name=span_name,
            inputs_summary=sanitize_for_logging(inputs_summary),
        )
        with _otel_span_context(span_name, handle) as otel_span:
            _set_otel_attribute(otel_span, "app.trace_id", handle.trace_id)
            _set_otel_attribute(otel_span, "app.span_id", handle.span_id)
            if handle.parent_span_id:
                _set_otel_attribute(otel_span, "app.parent_span_id", handle.parent_span_id)
            _set_otel_attribute(otel_span, "app.inputs_summary", _json_attribute(handle.inputs_summary))

            try:
                yield handle
            except Exception as exc:
                handle.set_error(exc)
                _set_otel_attribute(otel_span, "app.error", _json_attribute(exc))
                raise
            finally:
                end_time = utc_now_iso()
                duration_ms = (time.perf_counter() - handle._start_perf) * 1000
                event = TraceEvent(
                    trace_id=handle.trace_id,
                    span_id=handle.span_id,
                    parent_span_id=handle.parent_span_id,
                    span_name=handle.span_name,
                    start_time=handle._start_time,
                    end_time=end_time,
                    duration_ms=round(duration_ms, 2),
                    inputs_summary=sanitize_for_logging(handle.inputs_summary),
                    outputs_summary=sanitize_for_logging(handle.outputs_summary),
                    error=sanitize_for_logging(handle.error),
                )
                _set_otel_attribute(otel_span, "app.outputs_summary", _json_attribute(event.outputs_summary))
                _set_otel_attribute(otel_span, "app.duration_ms", event.duration_ms)
                write_jsonl(self.trace_path, event.model_dump())
