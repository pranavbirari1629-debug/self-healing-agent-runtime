"""Immutable, provider-independent LLM contracts and data models for shar.

This module provides normalized abstractions for exchanging structured data
with LLM providers:
- LLMRole & LLMFinishReason: Standardized discriminators for conversation and generation.
- FunctionCall: Immutable normalized function call descriptor with deep defensive copying.
- LLMUsage: Token consumption metrics.
- LLMResponse: Structured envelope capturing model generation, thoughts, and function calls.
- LLMMessage: Immutable conversation turn representation.
- LLMError & subclasses: Standardized exception hierarchy with credential redaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import re
from typing import Any, Optional, Sequence


# ---------------------------------------------------------------------------
# Credential Redaction & Sanitization
# ---------------------------------------------------------------------------

_CREDENTIAL_PATTERNS = (
    # Google API Key format: AIza followed by 35 alphanumeric or -_ characters
    re.compile(r"AIza[0-9A-Za-z\-_]{35}"),
    # Generic key/secret assignment with key-value syntax: e.g. api_key=xyz, key=xyz, password: xyz
    re.compile(
        r"(?i)\b(api_?key|key|token|secret|password|authorization)\b\s*[:=]\s*['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?"
    ),
    # Bearer authentication header: e.g. Bearer xyz
    re.compile(
        r"(?i)\b(bearer)\s+['\"]?([A-Za-z0-9_\-\.]{8,})['\"]?"
    ),
)

_SENSITIVE_METADATA_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "token",
        "secret",
        "password",
        "credentials",
    }
)


def sanitize_credentials(text: Any) -> str:
    """Redacts potential API keys, auth tokens, and secrets from text.

    Preserves descriptive variable names (e.g. 'GEMINI_API_KEY is not set') while
    redacting assigned values, Bearer tokens, and known key patterns.
    """
    if not isinstance(text, str):
        return str(text)

    sanitized = text
    for pattern in _CREDENTIAL_PATTERNS:

        def _replace_match(m: re.Match[str]) -> str:
            if m.lastindex and m.lastindex >= 2:
                prefix = m.group(1)
                if prefix.lower() == "bearer":
                    return f"{prefix} [REDACTED]"
                return f"{prefix}=[REDACTED]"
            return "[REDACTED]"

        sanitized = pattern.sub(_replace_match, sanitized)
    return sanitized


# ---------------------------------------------------------------------------
# Deep Defensive Copying Helpers
# ---------------------------------------------------------------------------


def _deep_copy_dict(d: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k, v in d.items():
        if not isinstance(k, str):
            raise TypeError(f"Dictionary keys must be strings, got {type(k).__name__}")
        result[k] = _deep_copy_value(v)
    return result


def _deep_copy_list(lst: Sequence[Any]) -> list[Any]:
    return [_deep_copy_value(v) for v in lst]


def _deep_copy_value(val: Any) -> Any:
    if isinstance(val, dict):
        return _deep_copy_dict(val)
    if isinstance(val, list):
        return _deep_copy_list(val)
    if isinstance(val, tuple):
        return tuple(_deep_copy_list(val))
    if isinstance(val, set):
        return set(val)
    if isinstance(val, frozenset):
        return frozenset(val)
    return val


def _clean_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    cleaned = _deep_copy_dict(meta)
    for key in list(cleaned.keys()):
        normalized = key.lower().replace("-", "_")
        if normalized in _SENSITIVE_METADATA_KEYS:
            cleaned[key] = "[REDACTED]"
    return cleaned


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class LLMRole(str, Enum):
    """Normalized role identifier for conversation turns."""

    SYSTEM = "system"
    USER = "user"
    MODEL = "model"
    TOOL = "tool"


class LLMFinishReason(str, Enum):
    """Normalized termination reason for an LLM generation."""

    STOP = "stop"
    TOOL_CALL = "tool_call"
    MAX_TOKENS = "max_tokens"
    SAFETY = "safety"
    ERROR = "error"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Function Call Descriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionCall:
    """Normalized descriptor of a tool/function call emitted by an LLM.

    Invariants:
    - name must be a valid, non-empty Python identifier string.
    - arguments must be a dict with string keys.
    - arguments is recursively defensively copied to prevent external mutation.
    - call_id must be None or a string.
    """

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: Optional[str] = None
    thought_signature: Optional[str] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("FunctionCall name must be a non-empty string")
        if not self.name.isidentifier():
            raise ValueError(
                f"FunctionCall name '{self.name}' must be a valid Python identifier"
            )
        if not isinstance(self.arguments, dict):
            raise TypeError(
                f"FunctionCall arguments must be a dict, got {type(self.arguments).__name__}"
            )
        if self.call_id is not None and not isinstance(self.call_id, str):
            raise TypeError("FunctionCall call_id must be None or a string")
        if self.thought_signature is not None and not isinstance(self.thought_signature, str):
            raise TypeError("FunctionCall thought_signature must be None or a string")

        # Deep defensive copy of arguments mapping
        object.__setattr__(self, "arguments", _deep_copy_dict(self.arguments))

    @property
    def tool_name(self) -> str:
        """Alias for name, providing direct interoperability with AgentAction.tool_name."""
        return self.name


# ---------------------------------------------------------------------------
# Token Usage Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMUsage:
    """Token consumption metrics for an LLM generation.

    Invariants:
    - All token counts must be non-negative integers.
    - Explicitly rejects bool values (due to bool being an int subclass in Python).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        for attr, val in (
            ("prompt_tokens", self.prompt_tokens),
            ("completion_tokens", self.completion_tokens),
            ("total_tokens", self.total_tokens),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                raise ValueError(
                    f"{attr} must be a non-negative integer, got {val!r}"
                )

        # Auto-compute total_tokens if omitted but parts were supplied
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            object.__setattr__(
                self, "total_tokens", self.prompt_tokens + self.completion_tokens
            )


# ---------------------------------------------------------------------------
# Normalized LLM Response
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMResponse:
    """Normalized envelope capturing the output of an LLM generation.

    Invariants:
    - finish_reason must be an LLMFinishReason enum.
    - content must be None or a string.
    - thought must be None or a string.
    - function_calls must be a tuple of FunctionCall instances.
    - usage must be None or an LLMUsage instance.
    - raw_metadata must be a dict with string keys, sanitized of credentials.
    """

    content: Optional[str] = None
    function_calls: tuple[FunctionCall, ...] = field(default_factory=tuple)
    finish_reason: LLMFinishReason = LLMFinishReason.STOP
    thought: Optional[str] = None
    usage: Optional[LLMUsage] = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.finish_reason, LLMFinishReason):
            raise TypeError(
                f"finish_reason must be an LLMFinishReason, got {type(self.finish_reason).__name__}"
            )
        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("content must be None or a string")
        if self.thought is not None and not isinstance(self.thought, str):
            raise TypeError("thought must be None or a string")
        if self.usage is not None and not isinstance(self.usage, LLMUsage):
            raise TypeError(
                f"usage must be None or an LLMUsage, got {type(self.usage).__name__}"
            )
        if not isinstance(self.raw_metadata, dict):
            raise TypeError("raw_metadata must be a dict")

        if isinstance(self.function_calls, (list, tuple)):
            norm_calls: list[FunctionCall] = []
            for fc in self.function_calls:
                if not isinstance(fc, FunctionCall):
                    raise TypeError(
                        f"function_calls items must be FunctionCall instances, got {type(fc).__name__}"
                    )
                norm_calls.append(fc)
            object.__setattr__(self, "function_calls", tuple(norm_calls))
        else:
            raise TypeError("function_calls must be a sequence of FunctionCall instances")

        # Sanitize and recursively deep copy raw metadata
        object.__setattr__(self, "raw_metadata", _clean_metadata(self.raw_metadata))

    @property
    def has_function_calls(self) -> bool:
        """Returns True if one or more function calls were requested by the model."""
        return len(self.function_calls) > 0


# ---------------------------------------------------------------------------
# Conversation Turn Message
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMMessage:
    """Normalized representation of a single conversation turn.

    Invariants:
    - role must be an LLMRole enum.
    - content must be None or a string.
    - function_calls must be a tuple of FunctionCall instances.
    - tool_call_id must be None or a string.
    - At least one of content or function_calls must be present.
    """

    role: LLMRole
    content: Optional[str] = None
    function_calls: tuple[FunctionCall, ...] = field(default_factory=tuple)
    tool_call_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.role, LLMRole):
            raise TypeError(f"role must be an LLMRole, got {type(self.role).__name__}")
        if self.content is not None and not isinstance(self.content, str):
            raise TypeError("content must be None or a string")
        if self.tool_call_id is not None and not isinstance(self.tool_call_id, str):
            raise TypeError("tool_call_id must be None or a string")

        if isinstance(self.function_calls, (list, tuple)):
            norm_calls: list[FunctionCall] = []
            for fc in self.function_calls:
                if not isinstance(fc, FunctionCall):
                    raise TypeError(
                        f"function_calls items must be FunctionCall instances, got {type(fc).__name__}"
                    )
                norm_calls.append(fc)
            object.__setattr__(self, "function_calls", tuple(norm_calls))
        else:
            raise TypeError("function_calls must be a sequence of FunctionCall instances")

        if self.content is None and len(self.function_calls) == 0:
            raise ValueError(
                "LLMMessage must have non-empty content or at least one function call"
            )


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------


class LLMError(Exception):
    """Base exception for all LLM and provider errors in shar.

    Automatically redacts sensitive API keys, authorization tokens, and credentials
    from error messages before formatting.
    """

    def __init__(self, message: str, provider: Optional[str] = None) -> None:
        self.raw_message = str(message)
        self.message = sanitize_credentials(self.raw_message)
        self.provider = provider
        super().__init__(self.message)


class LLMProviderError(LLMError):
    """Raised when an upstream provider returns a 5xx error or internal failure."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        status_code: Optional[int] = None,
    ) -> None:
        self.status_code = status_code
        super().__init__(message, provider=provider)


class LLMTimeoutError(LLMError):
    """Raised when an LLM provider call exceeds its wall-clock timeout budget."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        super().__init__(message, provider=provider)


class LLMRateLimitError(LLMError):
    """Raised when provider rate limits or quotas are exceeded (e.g. HTTP 429)."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        retry_after_seconds: Optional[float] = None,
    ) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message, provider=provider)


class LLMAuthenticationError(LLMError):
    """Raised when API credentials are missing, invalid, or forbidden (e.g. HTTP 401/403)."""

    def __init__(self, message: str, provider: Optional[str] = None) -> None:
        super().__init__(message, provider=provider)


class LLMConfigurationError(LLMError):
    """Raised when provider configuration or generation parameters are invalid."""

    def __init__(self, message: str, provider: Optional[str] = None) -> None:
        super().__init__(message, provider=provider)


class LLMResponseFormatError(LLMError):
    """Raised when a provider response is malformed, truncated, or unparseable."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        raw_response: Optional[str] = None,
    ) -> None:
        self.raw_response = (
            sanitize_credentials(raw_response) if raw_response is not None else None
        )
        super().__init__(message, provider=provider)
