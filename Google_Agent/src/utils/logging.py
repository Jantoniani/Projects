"""Logging setup shared by the CLI and API."""

from __future__ import annotations

import logging

from src.config import AppConfig


_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s - %(message)s"
_NOISY_THIRD_PARTY_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "mcp",
    "mcp.client.streamable_http",
)


def configure_logging(config: AppConfig) -> None:
    """Configure app logging while suppressing noisy transport-level logs."""

    log_level = getattr(logging, config.log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(level=log_level, format=_LOG_FORMAT)
    else:
        root_logger.setLevel(log_level)
        for handler in root_logger.handlers:
            if handler.formatter is None:
                handler.setFormatter(logging.Formatter(_LOG_FORMAT))

    root_logger.setLevel(log_level)

    # Keep our app logs configurable, but never let transport/client libraries
    # emit request URLs that may contain secrets such as Tavily query params.
    for logger_name in _NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(logger_name).setLevel(logging.WARNING)
