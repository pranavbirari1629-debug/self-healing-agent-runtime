"""Shared credential redaction and log/metadata sanitization utilities for shar.

Implemented using strictly the Python Standard Library with zero imports from
other shar modules so core runtime, logging, and LLM layers can safely reuse it
without circular dependencies.
"""

from __future__ import annotations

from enum import Enum
import re
from typing import Any, Sequence

_PLACEHOLDER_VALUES = frozenset({"none", "null", "true", "false", "[redacted]"})

# Standalone token prefixes (Google API keys, sk- style API keys, GitHub tokens)
_TOKEN_PREFIX_PATTERNS = (
    # Google API Key format: AIza followed by 20+ alphanumeric or -_ characters
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    # Non-Google API keys such as sk-... / sk-proj-... / sk-ant-... (including short variants)
    re.compile(r"\bsk-[A-Za-z0-9\-_]{4,}"),
)

# Bearer authentication tokens (supports short and long values, single/double quotes)
_BEARER_PATTERN = re.compile(
    r"""(?i)\b(?P<prefix>bearer)\s+(?P<vq>['"]?)(?P<val>[A-Za-z0-9_\-\.=+/]+)(?P=vq)"""
)

# Explicit secret-bearing key-value assignments (supports unquoted, single-quoted, and JSON double-quoted keys)
_EXPLICIT_SECRET_KEY_PATTERN = re.compile(
    r"""(?i)(?P<kq>['"]?)\b(?P<key>x-goog-api-key|x-api-key|api_?key|api-key|access_?token|auth_?token|refresh_?token|id_?token|client_?secret|secret_?key|private_?key|token|secret|password|passwd|authorization|credentials?)\b(?P=kq)(?P<sep>\s*[:=]\s*)(?:(?P<vq>['"])(?P<qval>[^'"]*?)(?P=vq)|(?P<uval>[^\s,;}\]'"]+))"""
)

# Generic 'key' word: strict for JSON-quoted keys and '=' assignments, conservative (>=8 chars) for unquoted 'key: ...'
# so legitimate errors like 'Missing key: user_id' are preserved.
_GENERIC_KEY_PATTERN = re.compile(
    r"""(?i)(?:(?P<kq>['"])\b(?P<key_q>key)\b(?P=kq)(?P<sep_q>\s*:\s*)(?P<vq_q>['"])(?P<val_q>[^'"]*?)(?P=vq_q)|\b(?P<key_eq>key)\b(?P<sep_eq>\s*=\s*)(?:(?P<vq_eq>['"])(?P<val_eq>[^'"]*?)(?P=vq_eq)|(?P<uval_eq>[^\s,;}\]'"]+))|\b(?P<key_u>key)\b(?P<sep_u>\s*:\s*)(?:(?P<vq_u>['"])(?P<val_u>[^'"]{8,})(?P=vq_u)|(?P<uval_u>[A-Za-z0-9_\-\.=+/]{8,})))"""
)

_SENSITIVE_METADATA_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "x_goog_api_key",
        "x_api_key",
        "authorization",
        "token",
        "access_token",
        "auth_token",
        "refresh_token",
        "id_token",
        "secret",
        "secret_key",
        "client_secret",
        "private_key",
        "password",
        "passwd",
        "credential",
        "credentials",
    }
)


def sanitize_credentials(text: Any) -> str:
    """Redacts potential API keys, auth tokens, JSON-quoted secrets, and passwords.

    Preserves descriptive variable names (e.g. 'GEMINI_API_KEY is not set') and
    ordinary diagnostic messages while redacting assigned secret values (including
    short secrets and JSON-quoted keys), Bearer tokens, AIza keys, and sk- tokens.
    """
    if not isinstance(text, str):
        text = str(text)

    sanitized = text
    for pattern in _TOKEN_PREFIX_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)

    def _sub_bearer(m: re.Match[str]) -> str:
        val = m.group("val")
        if not val or val.lower() in _PLACEHOLDER_VALUES:
            return m.group(0)
        vq = m.group("vq")
        return f"{m.group('prefix')} {vq}[REDACTED]{vq}"

    sanitized = _BEARER_PATTERN.sub(_sub_bearer, sanitized)

    def _sub_explicit(m: re.Match[str]) -> str:
        val = m.group("qval") if m.group("qval") is not None else m.group("uval")
        if not val or val.lower() in _PLACEHOLDER_VALUES:
            return m.group(0)
        # Preserve 'Authorization: Bearer [REDACTED]' produced by _BEARER_PATTERN
        if val.lower() == "bearer" and sanitized[m.end():].lstrip().startswith("[REDACTED]"):
            return m.group(0)
        kq = m.group("kq")
        vq = m.group("vq") or ""
        return f"{kq}{m.group('key')}{kq}{m.group('sep')}{vq}[REDACTED]{vq}"

    sanitized = _EXPLICIT_SECRET_KEY_PATTERN.sub(_sub_explicit, sanitized)

    def _sub_generic_key(m: re.Match[str]) -> str:
        if m.group("key_q") is not None:
            val = m.group("val_q")
            if not val or val.lower() in _PLACEHOLDER_VALUES:
                return m.group(0)
            return (
                f"{m.group('kq')}{m.group('key_q')}{m.group('kq')}"
                f"{m.group('sep_q')}{m.group('vq_q')}[REDACTED]{m.group('vq_q')}"
            )
        if m.group("key_eq") is not None:
            val = m.group("val_eq") if m.group("val_eq") is not None else m.group("uval_eq")
            if not val or val.lower() in _PLACEHOLDER_VALUES:
                return m.group(0)
            vq = m.group("vq_eq") or ""
            return f"{m.group('key_eq')}{m.group('sep_eq')}{vq}[REDACTED]{vq}"

        val = m.group("val_u") if m.group("val_u") is not None else m.group("uval_u")
        if not val or val.lower() in _PLACEHOLDER_VALUES:
            return m.group(0)
        vq = m.group("vq_u") or ""
        return f"{m.group('key_u')}{m.group('sep_u')}{vq}[REDACTED]{vq}"

    return _GENERIC_KEY_PATTERN.sub(_sub_generic_key, sanitized)


def is_sensitive_key(key: str) -> bool:
    """Returns True if a dictionary or metadata key name designates a sensitive value."""
    normalized = key.lower().replace("-", "_")
    return normalized in _SENSITIVE_METADATA_KEYS


def sanitize_structured_value(val: Any) -> Any:
    """Recursively sanitizes strings and sensitive dictionary keys for logs and metadata."""
    if isinstance(val, Enum):
        return sanitize_structured_value(val.value)
    if isinstance(val, str):
        return sanitize_credentials(val)
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    if isinstance(val, dict):
        result: dict[str, Any] = {}
        for k, v in val.items():
            key_str = str(k)
            if is_sensitive_key(key_str):
                result[key_str] = "[REDACTED]"
            else:
                result[key_str] = sanitize_structured_value(v)
        return result
    if isinstance(val, (list, tuple)):
        return [sanitize_structured_value(item) for item in val]
    if isinstance(val, (set, frozenset)):
        return sorted(sanitize_structured_value(item) for item in val)
    return sanitize_credentials(str(val))


def deep_copy_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Recursively copies a string-keyed dictionary."""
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
        return deep_copy_dict(val)
    if isinstance(val, list):
        return _deep_copy_list(val)
    if isinstance(val, tuple):
        return tuple(_deep_copy_list(val))
    if isinstance(val, set):
        return set(val)
    if isinstance(val, frozenset):
        return frozenset(val)
    return val


def clean_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Deep-copies a string-keyed metadata dict while redacting sensitive keys and string values."""
    copied = deep_copy_dict(meta)
    cleaned: dict[str, Any] = {}
    for key, val in copied.items():
        if is_sensitive_key(key):
            cleaned[key] = "[REDACTED]"
        else:
            cleaned[key] = sanitize_structured_value(val)
    return cleaned
