"""Provider-independent LLMPlanner implementing the AgentPlanner protocol.

This module provides the bounded, provider-agnostic planner:
- LLMPlanner: Deliberates actions using an injected LLMProvider.
- Converts AgentStep history into normalized LLM messages.
- Bounds prompt-history growth with configurable limits.
- Validates tool calls against available ToolSpec definitions before emitting AgentAction.
- Enforces credential hygiene across prompt messages, diagnostics, and thoughts.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional, Sequence

from shar.agent import AgentAction, AgentActionType, AgentPlanner, AgentStep
from shar.llm.models import (
    FunctionCall,
    LLMFinishReason,
    LLMMessage,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    sanitize_credentials,
)
from shar.llm.provider import LLMProvider
from shar.logger import setup_logger
from shar.tools import ToolExecutionResult, ToolSpec, _validate_type

# Default system instruction guiding the model's deliberation
DEFAULT_SYSTEM_INSTRUCTION = (
    "You are a reliable, self-healing task planning agent in the SHAR runtime. "
    "Deliberate step-by-step toward the user's goal using the provided tools. "
    "When a tool is needed, invoke exactly one tool call with conforming argument types. "
    "When the goal is fully achieved, provide your final answer. "
    "If the goal cannot be completed or is impossible, state that the goal failed."
)

# Matches a response consisting of a single markdown code fence (```json ... ``` or ``` ... ```)
_FENCED_JSON_RE = re.compile(
    r"^```(?:json)?(?=\s|\{)(.*)\s*```$",
    re.DOTALL | re.IGNORECASE,
)

# Line-level prefixes indicating a standalone or directive tool invocation line
_TOOL_INVOCATION_LINE_PREFIX_RE = re.compile(
    r"^(?:(?:[-*>]|\d+[.)])\s*)?(?:(?:tool\s*call|action|call|execute|run|invoke|tool)\s*:\s*)?$",
    re.IGNORECASE,
)

# Prospective or imperative phrases immediately preceding a plain-text tool call
_PROSPECTIVE_INVOCATION_RE = re.compile(
    r"(?:^|\b(?:will|would|shall|let\s+me|let's|going\s+to|about\s+to|"
    r"need\s+to|have\s+to|must|should|can|please|try(?:\s+to)?|attempting\s+to|"
    r"am|are|is|'m|'re|'s)\b[^.;!\n]*?)"
    r"\b(?:call|execute|run|invoke|use|calling|executing|running|invoking)\b"
    r"(?:\s+now)?\s*$"
    r"|\b(?:call|execute|run|invoke)\s+$"
    r"|^(?:calling|executing|running|invoking)\s+$",
    re.IGNORECASE,
)

# Negation markers that indicate a clause is NOT asking/attempting to invoke a tool
_CLAUSE_NEGATION_RE = re.compile(
    r"\b(?:not|never|don't|didn't|won't|cannot|can't|no\s+need\s+to|without)\b",
    re.IGNORECASE,
)

# Reporting/explanatory continuation immediately following a call expression (retrospective prose)
_REPORTING_AFTER_RE = re.compile(
    r"^\s*\([^()\n]*\)\s*(?:returned|gave|yielded|produced|computed|"
    r"evaluated|succeeded|failed|resulted|outputs?|was|is|equals?|=)",
    re.IGNORECASE,
)


class LLMPlanner:
    """Bounded, provider-independent LLM planner conforming to AgentPlanner.

    Responsibilities:
    - Formats goal and history into normalized LLM messages.
    - Limits prompt history growth with configurable bounds (never discarding goal or latest result).
    - Enforces deterministic sampling defaults (temperature=0.0).
    - Validates tool calls against available ToolSpec definitions before emitting AgentAction.
    - Rejects unknown tools, missing parameters, invalid argument types, and malformed outputs.
    - Maps valid completions to FINISH, tool calls to TOOL_CALL, and failures to FAIL.
    - Preserves credential hygiene by redacting potential secrets from deliberation thoughts.
    """

    def __init__(
        self,
        provider: LLMProvider,
        system_instruction: Optional[str] = DEFAULT_SYSTEM_INSTRUCTION,
        temperature: float = 0.0,
        max_history_steps: int = 10,
        max_tool_output_chars: int = 4000,
        timeout_seconds: Optional[float] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        if not hasattr(provider, "generate") or not callable(getattr(provider, "generate")):
            raise TypeError("provider must implement LLMProvider with a callable generate() method")
        if (
            not isinstance(temperature, (float, int))
            or isinstance(temperature, bool)
            or temperature < 0.0
        ):
            raise ValueError(f"temperature must be a non-negative float, got {temperature!r}")
        if (
            not isinstance(max_history_steps, int)
            or isinstance(max_history_steps, bool)
            or max_history_steps < 1
        ):
            raise ValueError(
                f"max_history_steps must be an integer >= 1, got {max_history_steps!r}"
            )
        if (
            not isinstance(max_tool_output_chars, int)
            or isinstance(max_tool_output_chars, bool)
            or max_tool_output_chars < 100
        ):
            raise ValueError(
                f"max_tool_output_chars must be an integer >= 100, got {max_tool_output_chars!r}"
            )
        if timeout_seconds is not None and (
            not isinstance(timeout_seconds, (float, int))
            or isinstance(timeout_seconds, bool)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                f"timeout_seconds must be positive if specified, got {timeout_seconds!r}"
            )

        self._provider = provider
        self._system_instruction = system_instruction
        self._temperature = float(temperature)
        self._max_history_steps = max_history_steps
        self._max_tool_output_chars = max_tool_output_chars
        self._timeout_seconds = float(timeout_seconds) if timeout_seconds is not None else None
        self._logger = logger or setup_logger("shar.llm.planner")

    def plan(
        self,
        goal: str,
        available_tools: Sequence[ToolSpec],
        history: Sequence[AgentStep],
    ) -> AgentAction:
        """Determines the next agent action using the configured LLM provider.

        Args:
            goal: The overarching user objective.
            available_tools: Permitted tools visible to the current caller.
            history: Chronological sequence of prior agent execution steps.

        Returns:
            An immutable AgentAction (TOOL_CALL, FINISH, or FAIL).

        Raises:
            LLMError: If the provider encounters an error (timeout, provider 5xx, auth, etc.).
            LLMResponseFormatError: If the provider returns an invalid response object.
        """
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("goal must be a non-empty string")

        # 1. Build bounded LLM messages from goal and history
        messages = self._build_messages(goal, history)

        # 2. Invoke provider (single attempt, no automatic retry loop)
        response = self._provider.generate(
            messages=messages,
            tools=available_tools,
            system_instruction=self._system_instruction,
            temperature=self._temperature,
            timeout_seconds=self._timeout_seconds,
        )

        # 3. Validate response envelope
        if not isinstance(response, LLMResponse):
            raise LLMResponseFormatError(
                f"Provider returned invalid response type '{type(response).__name__}', expected LLMResponse"
            )

        # 4. Parse response into AgentAction
        return self._parse_response(response, available_tools)

    def _build_messages(
        self,
        goal: str,
        history: Sequence[AgentStep],
    ) -> tuple[LLMMessage, ...]:
        """Converts goal and prior steps into a bounded sequence of LLMMessage turns."""
        messages: list[LLMMessage] = [
            LLMMessage(role=LLMRole.USER, content=f"Goal: {goal}")
        ]

        if not history:
            return tuple(messages)

        # Enforce history bound: keep the most recent max_history_steps steps
        if len(history) > self._max_history_steps:
            omitted = len(history) - self._max_history_steps
            retained_steps = history[-self._max_history_steps:]
            messages.append(
                LLMMessage(
                    role=LLMRole.USER,
                    content=f"[System Note: {omitted} earlier deliberation step(s) omitted to preserve context bounds.]",
                )
            )
        else:
            retained_steps = history

        # Convert retained steps into chronological turns
        for step in retained_steps:
            action = step.action
            if action.action_type == AgentActionType.TOOL_CALL:
                assert action.tool_name is not None
                fc = FunctionCall(
                    name=action.tool_name,
                    arguments=action.arguments,
                    call_id=action.call_id,
                    thought_signature=action.thought_signature,
                )
                messages.append(
                    LLMMessage(
                        role=LLMRole.MODEL,
                        function_calls=(fc,),
                        content=action.thought or None,
                    )
                )
                if step.tool_result is not None:
                    tool_content = self._format_tool_result(step.tool_result)
                    messages.append(
                        LLMMessage(
                            role=LLMRole.TOOL,
                            content=tool_content,
                            tool_call_id=action.tool_name,
                        )
                    )
            elif action.action_type == AgentActionType.FINISH:
                messages.append(
                    LLMMessage(
                        role=LLMRole.MODEL,
                        content=str(action.output) if action.output is not None else "Finished",
                    )
                )
            elif action.action_type == AgentActionType.FAIL:
                messages.append(
                    LLMMessage(
                        role=LLMRole.MODEL,
                        content=f"FAIL: {action.thought or 'Goal failed'}",
                    )
                )

        return tuple(messages)

    def _format_tool_result(self, result: ToolExecutionResult) -> str:
        """Serializes a ToolExecutionResult into a sanitized, length-bounded JSON string."""
        raw_output = result.output
        payload: dict[str, Any] = {
            "status": result.status.value,
            "is_verified": result.is_verified,
            "output": raw_output,
            "error": result.error,
        }
        serialized = json.dumps(payload, default=str)
        if len(serialized) > self._max_tool_output_chars:
            excess = len(serialized) - self._max_tool_output_chars
            payload["output"] = (
                str(raw_output)[: self._max_tool_output_chars]
                + f"... [truncated {excess} characters]"
            )
            serialized = json.dumps(payload, default=str)
        return sanitize_credentials(serialized)

    def _parse_response(
        self,
        response: LLMResponse,
        available_tools: Sequence[ToolSpec],
    ) -> AgentAction:
        """Maps an LLMResponse into an AgentAction, rejecting invalid or ambiguous outputs."""
        # 1. Check explicit model termination reasons
        if response.finish_reason == LLMFinishReason.ERROR:
            msg = sanitize_credentials(response.content or "Model execution terminated with error")
            return AgentAction(action_type=AgentActionType.FAIL, thought=f"Model error: {msg}")

        if response.finish_reason == LLMFinishReason.SAFETY:
            msg = sanitize_credentials(response.content or "Model blocked by safety filter")
            return AgentAction(action_type=AgentActionType.FAIL, thought=f"Safety block: {msg}")

        # 2. Check function calls
        if response.has_function_calls:
            if len(response.function_calls) > 1:
                return AgentAction(
                    action_type=AgentActionType.FAIL,
                    thought="Multiple concurrent function calls in a single step are not supported; expected exactly one.",
                )
            call = response.function_calls[0]
            return self._validate_and_build_tool_action(call, available_tools, response)

        # 3. No function calls: inspect content
        content = response.content
        if content is None or not content.strip():
            return AgentAction(
                action_type=AgentActionType.FAIL,
                thought="Ambiguous or empty model response: no tool calls and no completion text.",
            )

        clean_content = content.strip()

        # Check for model-declared explicit failure
        if self._is_explicit_failure(clean_content):
            return AgentAction(
                action_type=AgentActionType.FAIL,
                thought=sanitize_credentials(clean_content),
            )

        # Check if text appears to be an attempted tool call in plain text
        if self._looks_like_unparsed_tool_call(clean_content, available_tools):
            return AgentAction(
                action_type=AgentActionType.FAIL,
                thought=(
                    f"Ambiguous response: model text appears to invoke tool but no structured "
                    f"function call was emitted: {clean_content[:100]!r}"
                ),
            )

        # Valid text completion -> FINISH
        output_val = self._extract_finish_output(clean_content)
        thought_val = sanitize_credentials(response.thought or "")
        return AgentAction(
            action_type=AgentActionType.FINISH,
            output=output_val,
            thought=thought_val,
        )

    def _validate_and_build_tool_action(
        self,
        call: FunctionCall,
        available_tools: Sequence[ToolSpec],
        response: LLMResponse,
    ) -> AgentAction:
        """Validates tool call existence and argument conformity against available ToolSpec list."""
        tool_name = call.name
        tool_spec: Optional[ToolSpec] = None
        for t in available_tools:
            if t.name == tool_name:
                tool_spec = t
                break

        if tool_spec is None:
            available_names = sorted(t.name for t in available_tools)
            return AgentAction(
                action_type=AgentActionType.FAIL,
                thought=f"Unknown tool '{tool_name}'. Available tools: {available_names}",
            )

        val_error = self._validate_arguments(tool_spec, call.arguments)
        if val_error is not None:
            return AgentAction(
                action_type=AgentActionType.FAIL,
                thought=f"Tool call validation failed for '{tool_name}': {val_error}",
            )

        thought_val = sanitize_credentials(response.thought or response.content or "")
        return AgentAction(
            action_type=AgentActionType.TOOL_CALL,
            tool_name=tool_name,
            arguments=call.arguments,
            thought=thought_val,
            call_id=call.call_id,
            thought_signature=call.thought_signature,
        )

    def _validate_arguments(
        self,
        tool: ToolSpec,
        arguments: dict[str, Any],
    ) -> Optional[str]:
        """Validates arguments against ToolSpec parameters reusing runtime type validation."""
        if not isinstance(arguments, dict):
            return f"Arguments must be a dict, got {type(arguments).__name__}"

        # 1. Unexpected parameters
        allowed_names = {p.name for p in tool.parameters}
        unexpected = sorted(set(arguments.keys()) - allowed_names)
        if unexpected:
            return f"Unexpected argument(s): {unexpected}"

        # 2. Missing required parameters
        missing = [
            p.name for p in tool.parameters
            if p.required and p.name not in arguments
        ]
        if missing:
            return f"Missing required argument(s): {sorted(missing)}"

        # 3. Type conformity
        for param in tool.parameters:
            if param.name in arguments:
                val = arguments[param.name]
                if not _validate_type(val, param.type):
                    return (
                        f"Incompatible type for argument '{param.name}': "
                        f"expected {param.type.__name__}, got {type(val).__name__}"
                    )
        return None

    @staticmethod
    def _parse_json_object(text: str) -> Optional[dict[str, Any]]:
        """Parses a bare or markdown-fenced JSON object safely, returning None otherwise."""
        candidate = text.strip()
        fence_match = _FENCED_JSON_RE.match(candidate)
        if fence_match is not None:
            candidate = fence_match.group(1).strip()

        if candidate.startswith("{") and candidate.endswith("}"):
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    return data
            except Exception:
                return None
        return None

    def _is_explicit_failure(self, text: str) -> bool:
        """Detects whether model text explicitly declares goal failure."""
        lower = text.lower()
        if lower.startswith("fail:") or lower.startswith("failed:") or lower.startswith("[fail]"):
            return True
        data = self._parse_json_object(text)
        if data is not None:
            if data.get("action") == "fail" or data.get("status") in (
                "fail",
                "failed",
                "failure",
            ):
                return True
        return False

    def _looks_like_unparsed_tool_call(
        self,
        text: str,
        available_tools: Sequence[ToolSpec],
    ) -> bool:
        """Detects if model emitted text that looks like a tool invocation without function call.

        Distinguishes actual text-formatted invocation attempts (standalone call expressions,
        directive prefixes like ``Action: tool(...)``, or prospective phrases like
        ``I will execute tool(...)``) from ordinary retrospective or descriptive prose
        (e.g., ``I called tool(...) and got 42.`` or ``The tool(...) call returned 42.``).
        """
        for t in available_tools:
            pattern = rf"\b{re.escape(t.name)}(?=\(|\s+\([^()\n]*=)"
            for match in re.finditer(pattern, text):
                start = match.start()
                after = text[match.end():]

                # Reporting/explanatory continuation indicates retrospective summary prose
                if _REPORTING_AFTER_RE.match(after):
                    continue

                # Check standalone/directive line form (e.g. `tool(...)`, `Action: tool(...)`, code block)
                line_start = text.rfind("\n", 0, start) + 1
                line_before = text[line_start:start].strip().lstrip("`").strip()
                if _TOOL_INVOCATION_LINE_PREFIX_RE.match(line_before):
                    return True

                # Check same-clause prospective/imperative invocation phrases
                clause_start = max(
                    text.rfind(".", 0, start),
                    text.rfind("!", 0, start),
                    text.rfind("?", 0, start),
                    text.rfind(";", 0, start),
                    text.rfind("\n", 0, start),
                ) + 1
                clause_before = text[clause_start:start].lstrip()
                if _CLAUSE_NEGATION_RE.search(clause_before):
                    continue
                if _PROSPECTIVE_INVOCATION_RE.search(clause_before):
                    return True

        return False

    def _extract_finish_output(self, text: str) -> Any:
        """Extracts structured output from bare or fenced JSON payload if present, else returns text."""
        data = self._parse_json_object(text)
        if data is not None:
            if "output" in data:
                return data["output"]
            return data
        return text
