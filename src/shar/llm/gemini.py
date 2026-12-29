"""Provider-specific Gemini REST API adapter for the shar runtime.

This module provides the GeminiProvider implementing the LLMProvider protocol:
- Translates normalized LLMMessage and ToolSpec objects to the Gemini REST API format.
- Parses Gemini responses into immutable, validated LLMResponse and FunctionCall models.
- Sends authentication using the official 'x-goog-api-key' request header (NEVER in URL).
- Maps HTTP status codes and error payloads into the standardized LLMError hierarchy.
- Enforces strict response-size limits and timeout controls.
- Does not add third-party runtime dependencies (uses standard library urllib.request).
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
from typing import Any, Callable, Optional, Sequence
import urllib.error
import urllib.request

from shar.llm.models import (
    FunctionCall,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMFinishReason,
    LLMMessage,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    LLMUsage,
    sanitize_credentials,
)
from shar.llm.provider import LLMProvider
from shar.logger import setup_logger
from shar.tools import ToolSpec

# Default base endpoint and model for Google Gemini Generative Language API
DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

# Strict URL-safe pattern for Gemini model identifiers interpolated into endpoint paths
_VALID_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:-]+$")

# Type mappings from Python standard types to Gemini OpenAPI types
_TYPE_MAPPINGS: dict[type, str] = {
    str: "STRING",
    int: "INTEGER",
    float: "NUMBER",
    bool: "BOOLEAN",
    list: "ARRAY",
    dict: "OBJECT",
}


def _convert_tool_to_declaration(tool: ToolSpec) -> dict[str, Any]:
    """Converts a ToolSpec into a Gemini functionDeclaration schema."""
    properties: dict[str, Any] = {}
    required_names: list[str] = []

    for param in tool.parameters:
        if param.type not in _TYPE_MAPPINGS:
            raise LLMConfigurationError(
                f"Unsupported parameter type '{param.type.__name__}' for tool '{tool.name}'. "
                f"Supported types: {[t.__name__ for t in _TYPE_MAPPINGS.keys()]}",
                provider="gemini",
            )
        gemini_type = _TYPE_MAPPINGS[param.type]
        schema: dict[str, Any] = {"type": gemini_type}
        if param.description:
            schema["description"] = param.description
        if param.type is list:
            schema["items"] = {"type": "STRING"}
        properties[param.name] = schema
        if param.required:
            required_names.append(param.name)

    decl: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "parameters": {
            "type": "OBJECT",
            "properties": properties,
        },
    }
    if required_names:
        decl["parameters"]["required"] = sorted(required_names)
    return decl


def _parse_tool_content(content: Optional[str]) -> dict[str, Any]:
    """Parses a tool response content string into a JSON dictionary payload."""
    if not content:
        return {"output": ""}
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
        return {"output": parsed}
    except Exception:
        return {"output": content}


def _convert_messages(
    messages: Sequence[LLMMessage],
) -> tuple[Optional[str], list[dict[str, Any]]]:
    """Converts normalized LLMMessage turns into Gemini contents and extracts system instruction."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    # Maps opaque FunctionCall.call_id -> function name so LLMRole.TOOL turns using
    # provider call IDs resolve cleanly to Gemini's required functionResponse.name.
    call_id_to_name: dict[str, str] = {}

    for msg in messages:
        if msg.role == LLMRole.SYSTEM:
            if msg.content:
                system_parts.append(msg.content)
        elif msg.role == LLMRole.USER:
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": msg.content or ""}],
                }
            )
        elif msg.role == LLMRole.MODEL:
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for fc in msg.function_calls:
                if fc.call_id:
                    call_id_to_name[fc.call_id] = fc.name
                fc_part: dict[str, Any] = {
                    "functionCall": {
                        "name": fc.name,
                        "args": fc.arguments,
                    }
                }
                if fc.thought_signature:
                    fc_part["thoughtSignature"] = fc.thought_signature
                parts.append(fc_part)
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif msg.role == LLMRole.TOOL:
            response_payload = _parse_tool_content(msg.content)
            fn_name = (
                call_id_to_name.get(msg.tool_call_id, msg.tool_call_id)
                if msg.tool_call_id
                else "tool"
            )
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": fn_name,
                                "response": response_payload,
                            }
                        }
                    ],
                }
            )

    system_instruction = "\n\n".join(system_parts) if system_parts else None
    return system_instruction, contents


def _extract_error_message(body: bytes, status_code: int) -> str:
    """Safely extracts human-readable error details from a raw HTTP response body."""
    try:
        data = json.loads(body.decode("utf-8", errors="replace"))
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and "message" in err:
                return str(err["message"])
            if "message" in data:
                return str(data["message"])
    except Exception:
        pass
    text = body.decode("utf-8", errors="replace").strip()
    return text[:200] if text else f"HTTP {status_code}"


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Attempts to parse a Retry-After header value into seconds."""
    if not value:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _default_transport(
    request: urllib.request.Request,
    timeout: Optional[float],
    max_bytes: int,
) -> tuple[int, dict[str, str], bytes]:
    """Standard library HTTP transport implementation using urllib.request.urlopen."""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status_code = getattr(response, "status", None) or response.getcode()
            headers = {k.lower(): v for k, v in response.headers.items()}
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise LLMResponseFormatError(
                    f"Gemini API response exceeded max body size of {max_bytes} bytes",
                    provider="gemini",
                )
            return status_code, headers, body
    except urllib.error.HTTPError as err:
        status_code = err.code
        headers = {k.lower(): v for k, v in err.headers.items()} if err.headers else {}
        body = err.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise LLMResponseFormatError(
                f"Gemini API error response exceeded max body size of {max_bytes} bytes",
                provider="gemini",
            )
        return status_code, headers, body


class GeminiProvider:
    """Gemini REST API adapter conforming to the LLMProvider protocol.

    Features:
    - Zero mandatory third-party runtime dependencies.
    - Resolves credentials safely from GEMINI_API_KEY environment variable.
    - Sends authentication via 'x-goog-api-key' request header (NEVER in URL).
    - Translates ToolSpec instances to Gemini functionDeclarations.
    - Normalizes Gemini tool calls and candidates into immutable LLMResponse models.
    - Translates HTTP errors (401, 403, 429, 5xx) to the LLMError hierarchy.
    - Enforces timeout budgets and response-size limits.
    """

    def __init__(
        self,
        model: str = DEFAULT_GEMINI_MODEL,
        api_key: Optional[str] = None,
        api_base_url: Optional[str] = None,
        default_timeout_seconds: float = 30.0,
        max_response_bytes: int = 10 * 1024 * 1024,
        transport: Optional[
            Callable[[urllib.request.Request, Optional[float]], tuple[int, dict[str, str], bytes]]
        ] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        normalized_model = model.strip()
        if ".." in normalized_model or not _VALID_MODEL_NAME_RE.match(normalized_model):
            raise ValueError(
                f"model must be a valid URL-safe identifier, got {model!r}"
            )
        if default_timeout_seconds <= 0:
            raise ValueError("default_timeout_seconds must be positive")
        if max_response_bytes < 1024:
            raise ValueError("max_response_bytes must be at least 1024 bytes")

        self._model = normalized_model
        self._api_base_url = (
            api_base_url.rstrip("/")
            if api_base_url
            else DEFAULT_GEMINI_BASE_URL
        )
        self._default_timeout = float(default_timeout_seconds)
        self._max_response_bytes = max_response_bytes
        self._transport = transport
        self._logger = logger or setup_logger("shar.llm.gemini")

        # Resolve API key from constructor parameter or GEMINI_API_KEY environment variable
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if resolved_key is None or not resolved_key.strip():
            raise LLMAuthenticationError(
                "GEMINI_API_KEY is not set or empty. Provide via environment variable or api_key parameter.",
                provider="gemini",
            )
        self._api_key = resolved_key.strip()

    @property
    def provider_name(self) -> str:
        """Identifier for this provider backend."""
        return "gemini"

    @property
    def model_name(self) -> str:
        """Active model identifier."""
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolSpec] = (),
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        """Executes a content generation request to the Gemini API."""
        if not messages:
            raise LLMConfigurationError("messages sequence cannot be empty", provider="gemini")

        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout
        if timeout <= 0:
            raise LLMConfigurationError("timeout_seconds must be positive", provider="gemini")

        # 1. Build request URL without API key (NEVER expose credentials in URL)
        url = f"{self._api_base_url}/{self._model}:generateContent"

        # 2. Build request body
        extracted_sys, contents = _convert_messages(messages)
        sys_segments = [s for s in (system_instruction, extracted_sys) if s and s.strip()]
        final_sys = "\n\n".join(sys_segments) if sys_segments else None

        request_body: dict[str, Any] = {"contents": contents}

        if final_sys:
            request_body["system_instruction"] = {
                "parts": [{"text": final_sys}]
            }

        if tools:
            function_declarations = [_convert_tool_to_declaration(t) for t in tools]
            request_body["tools"] = [{"function_declarations": function_declarations}]

        gen_config: dict[str, Any] = {}
        if temperature is not None:
            if not isinstance(temperature, (float, int)) or isinstance(temperature, bool) or temperature < 0.0:
                raise LLMConfigurationError(
                    f"temperature must be a non-negative float, got {temperature!r}",
                    provider="gemini",
                )
            gen_config["temperature"] = float(temperature)
        if max_output_tokens is not None:
            if not isinstance(max_output_tokens, int) or isinstance(max_output_tokens, bool) or max_output_tokens < 1:
                raise LLMConfigurationError(
                    f"max_output_tokens must be an integer >= 1, got {max_output_tokens!r}",
                    provider="gemini",
                )
            gen_config["maxOutputTokens"] = int(max_output_tokens)
        if gen_config:
            request_body["generationConfig"] = gen_config

        serialized_body = json.dumps(request_body).encode("utf-8")

        # 3. Build HTTP request with header-based authentication
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }
        req = urllib.request.Request(url, data=serialized_body, headers=headers, method="POST")

        # 4. Dispatch request via transport
        status_code, resp_headers, body_bytes = self._execute_http(req, timeout)

        # 5. Handle non-200 HTTP status codes
        if status_code != 200:
            err_msg = _extract_error_message(body_bytes, status_code)
            if status_code in (401, 403):
                raise LLMAuthenticationError(
                    f"Gemini API authentication failed (HTTP {status_code}): {err_msg}",
                    provider="gemini",
                )
            if status_code == 429:
                retry_after = _parse_retry_after(resp_headers.get("retry-after"))
                raise LLMRateLimitError(
                    f"Gemini API rate limit exceeded (HTTP 429): {err_msg}",
                    provider="gemini",
                    retry_after_seconds=retry_after,
                )
            if status_code == 400:
                raise LLMConfigurationError(
                    f"Gemini API bad request (HTTP 400): {err_msg}",
                    provider="gemini",
                )
            if status_code >= 500:
                raise LLMProviderError(
                    f"Gemini API server error (HTTP {status_code}): {err_msg}",
                    provider="gemini",
                    status_code=status_code,
                )
            raise LLMProviderError(
                f"Gemini API request failed with HTTP {status_code}: {err_msg}",
                provider="gemini",
                status_code=status_code,
            )

        # 6. Parse JSON response
        try:
            data = json.loads(body_bytes.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LLMResponseFormatError(
                f"Invalid JSON returned by Gemini API: {exc}",
                provider="gemini",
                raw_response=body_bytes.decode("utf-8", errors="replace"),
            ) from exc

        # 7. Convert parsed response to normalized LLMResponse
        return self._parse_gemini_response(data)

    def _execute_http(
        self,
        request: urllib.request.Request,
        timeout: float,
    ) -> tuple[int, dict[str, str], bytes]:
        """Dispatches an HTTP request, catching socket and connection exceptions."""
        try:
            if self._transport is not None:
                return self._transport(request, timeout)
            return _default_transport(request, timeout, self._max_response_bytes)
        except (socket.timeout, TimeoutError) as exc:
            raise LLMTimeoutError(
                f"Gemini API request timed out after {timeout} seconds",
                provider="gemini",
                timeout_seconds=timeout,
            ) from exc
        except urllib.error.URLError as exc:
            reason = getattr(exc, "reason", None)
            if isinstance(reason, (socket.timeout, TimeoutError)) or (
                isinstance(reason, str) and "timed out" in reason.lower()
            ):
                raise LLMTimeoutError(
                    f"Gemini API request timed out: {reason}",
                    provider="gemini",
                    timeout_seconds=timeout,
                ) from exc
            raise LLMProviderError(
                f"Gemini API connection error: {reason or exc}",
                provider="gemini",
            ) from exc

    def _parse_gemini_response(self, data: dict[str, Any]) -> LLMResponse:
        """Parses a raw Gemini response dictionary into an immutable LLMResponse."""
        if not isinstance(data, dict):
            raise LLMResponseFormatError(
                f"Expected JSON object from Gemini API, got {type(data).__name__}",
                provider="gemini",
            )

        # Check prompt-level safety blocks
        prompt_feedback = data.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            block_reason = prompt_feedback["blockReason"]
            return LLMResponse(
                content=None,
                finish_reason=LLMFinishReason.SAFETY,
                thought=f"Prompt blocked by safety filter: {block_reason}",
                raw_metadata=data,
            )

        candidates = data.get("candidates")
        if candidates is None:
            raise LLMResponseFormatError(
                "Gemini response missing 'candidates' field",
                provider="gemini",
            )
        if not isinstance(candidates, list) or len(candidates) == 0:
            raise LLMResponseFormatError(
                "Gemini response contains empty 'candidates' list",
                provider="gemini",
            )

        candidate = candidates[0]
        if not isinstance(candidate, dict):
            raise LLMResponseFormatError(
                "Gemini candidate is not a JSON object",
                provider="gemini",
            )

        raw_finish_reason = candidate.get("finishReason", "STOP")
        if raw_finish_reason in ("SAFETY", "RECITATION"):
            return LLMResponse(
                content=None,
                finish_reason=LLMFinishReason.SAFETY,
                thought=f"Generation stopped by safety filter: {raw_finish_reason}",
                raw_metadata=data,
            )

        content_obj = candidate.get("content")
        if not isinstance(content_obj, dict):
            if raw_finish_reason == "MAX_TOKENS":
                return LLMResponse(
                    content=None,
                    finish_reason=LLMFinishReason.MAX_TOKENS,
                    raw_metadata=data,
                )
            raise LLMResponseFormatError(
                "Gemini candidate missing 'content' object",
                provider="gemini",
            )

        parts = content_obj.get("parts")
        if not isinstance(parts, list):
            raise LLMResponseFormatError(
                "Gemini candidate content missing 'parts' list",
                provider="gemini",
            )

        texts: list[str] = []
        thoughts: list[str] = []
        function_calls: list[FunctionCall] = []

        for idx, part in enumerate(parts):
            if not isinstance(part, dict):
                raise LLMResponseFormatError(
                    f"Candidate part at index {idx} is not a dictionary",
                    provider="gemini",
                )
            if "text" in part:
                t = part["text"]
                if isinstance(t, str):
                    if part.get("thought") is True:
                        thoughts.append(t)
                    else:
                        texts.append(t)
            if "functionCall" in part:
                fc_dict = part["functionCall"]
                if not isinstance(fc_dict, dict):
                    raise LLMResponseFormatError(
                        f"Invalid 'functionCall' structure at index {idx}",
                        provider="gemini",
                    )
                name = fc_dict.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise LLMResponseFormatError(
                        f"Missing or invalid function name at index {idx}",
                        provider="gemini",
                    )
                args = fc_dict.get("args", {})
                if not isinstance(args, dict):
                    raise LLMResponseFormatError(
                        f"Arguments for function '{name}' must be a dictionary",
                        provider="gemini",
                    )
                sig = (
                    part.get("thoughtSignature")
                    or part.get("thought_signature")
                    or (fc_dict.get("thoughtSignature") if isinstance(fc_dict, dict) else None)
                    or (fc_dict.get("thought_signature") if isinstance(fc_dict, dict) else None)
                )
                if sig is not None and not isinstance(sig, str):
                    sig = str(sig)
                function_calls.append(FunctionCall(name=name, arguments=args, thought_signature=sig))

        # Crucial invariant: if function calls are present, finish_reason is TOOL_CALL
        if function_calls:
            finish_reason = LLMFinishReason.TOOL_CALL
        elif raw_finish_reason == "MAX_TOKENS":
            finish_reason = LLMFinishReason.MAX_TOKENS
        elif raw_finish_reason == "STOP":
            finish_reason = LLMFinishReason.STOP
        else:
            finish_reason = LLMFinishReason.UNKNOWN

        content_str = "\n".join(texts) if texts else None
        thought_str = "\n".join(thoughts) if thoughts else None

        # Parse usage metadata
        usage: Optional[LLMUsage] = None
        usage_data = data.get("usageMetadata")
        if isinstance(usage_data, dict):
            p_tokens = usage_data.get("promptTokenCount", 0)
            c_tokens = usage_data.get("candidatesTokenCount", 0)
            t_tokens = usage_data.get("totalTokenCount", 0)
            if (
                isinstance(p_tokens, int)
                and not isinstance(p_tokens, bool)
                and isinstance(c_tokens, int)
                and not isinstance(c_tokens, bool)
                and isinstance(t_tokens, int)
                and not isinstance(t_tokens, bool)
                and p_tokens >= 0
                and c_tokens >= 0
                and t_tokens >= 0
            ):
                usage = LLMUsage(
                    prompt_tokens=p_tokens,
                    completion_tokens=c_tokens,
                    total_tokens=t_tokens,
                )

        return LLMResponse(
            content=content_str,
            function_calls=tuple(function_calls),
            finish_reason=finish_reason,
            thought=thought_str,
            usage=usage,
            raw_metadata=data,
        )
