"""Structured JSON logging with correlation ID support for the shar runtime.

Provides a standard library based JSON logging formatter and setup utility
to ensure all runtime events are machine-readable and traceable.
"""

from __future__ import annotations

import datetime
import json
import logging
import sys
from typing import Any, Optional

from shar.security import (
    is_sensitive_key,
    sanitize_credentials,
    sanitize_structured_value,
)

# Built-in LogRecord fields that should not be re-emitted as custom extra fields
_STANDARD_LOG_RECORD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime"}

# Preferred ordering for canonical SHAR structured log attributes
_PREFERRED_EXTRA_ATTRS = (
    "task_name",
    "tool_name",
    "outcome",
    "status",
    "terminal_status",
    "failure_type",
    "verification",
    "verification_status",
    "attempts",
    "total_attempts",
    "attempt_number",
    "delay",
    "delay_seconds",
    "execution_time_ms",
    "total_elapsed_ms",
)


class JsonFormatter(logging.Formatter):
    """Custom logging formatter that serializes log records into sanitized JSON strings."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp_iso = datetime.datetime.fromtimestamp(
            record.created, tz=datetime.timezone.utc
        ).isoformat()

        log_data: dict[str, Any] = {
            "timestamp": timestamp_iso,
            "level": record.levelname,
            "logger": record.name,
            "message": sanitize_credentials(record.getMessage()),
        }

        # Include correlation_id if provided and non-empty on the record
        correlation_id = getattr(record, "correlation_id", None)
        if correlation_id:
            log_data["correlation_id"] = sanitize_structured_value(correlation_id)

        seen_attrs = set(_STANDARD_LOG_RECORD_ATTRS) | {"correlation_id"}

        # Emit preferred contextual attributes first, then any additional caller extra fields
        for attr in _PREFERRED_EXTRA_ATTRS:
            seen_attrs.add(attr)
            val = getattr(record, attr, None)
            if val is not None:
                log_data[attr] = sanitize_structured_value(val)

        for attr, val in record.__dict__.items():
            if attr in seen_attrs or attr.startswith("_") or val is None:
                continue
            if is_sensitive_key(attr):
                log_data[attr] = "[REDACTED]"
            else:
                log_data[attr] = sanitize_structured_value(val)

        # Handle exception information if attached (always credential-sanitized)
        if record.exc_info:
            log_data["exc_info"] = sanitize_credentials(
                self.formatException(record.exc_info)
            )

        return json.dumps(
            log_data, default=lambda obj: sanitize_credentials(str(obj))
        )


def setup_logger(
    name: str = "shar",
    level: int = logging.INFO,
    stream: Optional[Any] = None,
) -> logging.Logger:
    """Configures and returns a logger with structured JSON formatting.

    Args:
        name: The logger name hierarchy (defaults to "shar").
        level: Logging threshold level (defaults to INFO).
        stream: Optional output stream (defaults to sys.stdout).

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid adding duplicate handlers if already configured
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)

    # Prevent propagating to root logger to avoid double logging with standard formatters
    logger.propagate = False
    return logger
