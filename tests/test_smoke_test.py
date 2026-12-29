"""Deterministic unit tests for scripts/gemini_smoke_test.py."""

import json
from typing import Optional
import pytest

from scripts.gemini_smoke_test import (
    DEFAULT_SMOKE_TIMEOUT_SECONDS,
    main,
    resolve_model,
    run_text_smoke_test,
    run_tool_smoke_test,
)
from shar.llm import (
    DEFAULT_GEMINI_MODEL,
    FunctionCall,
    GeminiProvider,
    LLMAuthenticationError,
    LLMFinishReason,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    LLMUsage,
)


class MockSmokeProvider:
    """Mock LLMProvider for deterministic smoke-test validation."""

    def __init__(
        self,
        responses: Optional[list[LLMResponse | Exception]] = None,
        model_name: str = "gemini-3.8-flash",
    ) -> None:
        self._responses = list(responses or [])
        self._model_name = model_name
        self.recorded_calls = []

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(self, *args, **kwargs) -> LLMResponse:
        self.recorded_calls.append({"args": args, "kwargs": kwargs})
        if not self._responses:
            return LLMResponse(content="PONG")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


# ---------------------------------------------------------------------------
# 1. Text Smoke Test Tests
# ---------------------------------------------------------------------------


def test_text_smoke_test_success():
    output_lines: list[str] = []
    mock_resp = LLMResponse(
        content="PONG",
        finish_reason=LLMFinishReason.STOP,
        usage=LLMUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
    )
    provider = MockSmokeProvider([mock_resp])

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is True
    full_output = "\n".join(output_lines)
    assert "Status: SUCCESS" in full_output
    assert "'PONG'" in full_output
    assert "Target Model: gemini-3.8-flash" in full_output
    assert "prompt=5, completion=2, total=7" in full_output


def test_text_smoke_test_injected_alternative_model():
    output_lines: list[str] = []
    mock_resp = LLMResponse(content="PONG", finish_reason=LLMFinishReason.STOP)
    provider = MockSmokeProvider([mock_resp], model_name="gemini-3.6-flash")

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is True
    full_output = "\n".join(output_lines)
    assert "Status: SUCCESS" in full_output
    assert "Target Model: gemini-3.6-flash" in full_output


def test_text_smoke_test_missing_credentials(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    output_lines: list[str] = []

    # Call with provider=None so it checks credentials
    success = run_text_smoke_test(provider=None, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [MissingCredentials]" in full_output
    assert "GEMINI_API_KEY environment variable is not set" in full_output


def test_text_smoke_test_authentication_error():
    output_lines: list[str] = []
    provider = MockSmokeProvider(
        [LLMAuthenticationError("API key not valid: key=AIzaSySecret12345678901234567890123")]
    )

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [AuthenticationError]" in full_output
    # Must be sanitized
    assert "AIzaSySecret" not in full_output
    assert "[REDACTED]" in full_output


def test_text_smoke_test_rate_limit_error():
    output_lines: list[str] = []
    provider = MockSmokeProvider(
        [LLMRateLimitError("Resource quota exceeded", retry_after_seconds=30.0)]
    )

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [RateLimitError]" in full_output
    assert "Retry After: 30.0 seconds" in full_output


def test_text_smoke_test_timeout_error():
    output_lines: list[str] = []
    provider = MockSmokeProvider([LLMTimeoutError("Socket deadline exceeded")])

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [TimeoutError]" in full_output


def test_text_smoke_test_provider_error():
    output_lines: list[str] = []
    provider = MockSmokeProvider([LLMProviderError("Server unavailable", status_code=503)])

    success = run_text_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [ProviderError]" in full_output
    assert "HTTP Status: 503" in full_output


# ---------------------------------------------------------------------------
# 2. Tool-Calling Smoke Test Tests
# ---------------------------------------------------------------------------


def test_tool_smoke_test_success():
    output_lines: list[str] = []
    # 2-step mock response:
    # Turn 1: tool call to add_integers(a=18, b=24)
    # Turn 2: finish with "42"
    resp_1 = LLMResponse(
        function_calls=(
            FunctionCall(name="add_integers", arguments={"a": 18, "b": 24}),
        ),
        finish_reason=LLMFinishReason.TOOL_CALL,
    )
    resp_2 = LLMResponse(
        content="The sum of 18 and 24 is 42.",
        finish_reason=LLMFinishReason.STOP,
    )
    provider = MockSmokeProvider([resp_1, resp_2])

    success = run_tool_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is True
    full_output = "\n".join(output_lines)
    assert "Status: SUCCESS" in full_output
    assert "Agent Status:        completed (verified=True)" in full_output
    assert "Final Output:        The sum of 18 and 24 is 42." in full_output
    assert "Deliberation Steps:  2" in full_output
    assert "Tool Calls Executed: 1" in full_output


def test_tool_smoke_test_injected_alternative_model():
    output_lines: list[str] = []
    resp_1 = LLMResponse(
        function_calls=(
            FunctionCall(name="add_integers", arguments={"a": 18, "b": 24}),
        ),
        finish_reason=LLMFinishReason.TOOL_CALL,
    )
    resp_2 = LLMResponse(
        content="The sum of 18 and 24 is 42.",
        finish_reason=LLMFinishReason.STOP,
    )
    provider = MockSmokeProvider([resp_1, resp_2], model_name="gemini-3.6-flash")

    success = run_tool_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is True
    full_output = "\n".join(output_lines)
    assert "Status: SUCCESS" in full_output
    assert "Target Model: gemini-3.6-flash" in full_output


def test_tool_smoke_test_missing_credentials(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    output_lines: list[str] = []

    success = run_tool_smoke_test(provider=None, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED [MissingCredentials]" in full_output


def test_tool_smoke_test_provider_timeout():
    output_lines: list[str] = []
    provider = MockSmokeProvider([LLMTimeoutError("Socket timeout on step 1")])

    success = run_tool_smoke_test(provider=provider, print_fn=output_lines.append)

    assert success is False
    full_output = "\n".join(output_lines)
    assert "Status: FAILED" in full_output
    assert "planning_error" in full_output
    assert "LLMTimeoutError" in full_output


# ---------------------------------------------------------------------------
# 3. CLI Entrypoint Tests
# ---------------------------------------------------------------------------


def test_cli_help(capsys):
    ret = main(["help"])
    assert ret == 0
    captured = capsys.readouterr()
    assert "Usage:" in captured.out
    assert "gemini_smoke_test.py text" in captured.out
    assert "gemini_smoke_test.py tool" in captured.out


# ---------------------------------------------------------------------------
# 4. Model Selection and Precedence Tests
# ---------------------------------------------------------------------------


def test_model_selection_default_fallback(monkeypatch):
    """When no CLI model is given and GEMINI_MODEL is unset, resolves to DEFAULT_GEMINI_MODEL."""
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert resolve_model() == DEFAULT_GEMINI_MODEL
    assert resolve_model(None) == DEFAULT_GEMINI_MODEL
    assert resolve_model("") == DEFAULT_GEMINI_MODEL
    assert resolve_model("   ") == DEFAULT_GEMINI_MODEL


def test_model_selection_environment_variable(monkeypatch):
    """When GEMINI_MODEL is set and no CLI model is passed, resolves to the env var."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")
    assert resolve_model() == "gemini-2.5-pro"
    assert resolve_model(None) == "gemini-2.5-pro"
    assert resolve_model("") == "gemini-2.5-pro"


def test_model_selection_cli_explicit(monkeypatch):
    """When an explicit CLI model is provided, it is returned (trimmed)."""
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert resolve_model("gemini-3.6-flash") == "gemini-3.6-flash"
    assert resolve_model("  gemini-1.5-pro  ") == "gemini-1.5-pro"


def test_model_selection_cli_precedence_over_env(monkeypatch):
    """CLI argument takes strict precedence over GEMINI_MODEL environment variable."""
    monkeypatch.setenv("GEMINI_MODEL", "gemini-env-fallback")
    assert resolve_model("gemini-cli-override") == "gemini-cli-override"


def test_cli_model_flag_passed_to_runner(monkeypatch):
    """CLI flag --model passes the model name to run_text_smoke_test and run_tool_smoke_test."""
    recorded_text = {}
    recorded_tool = {}

    def mock_run_text(provider=None, print_fn=print, model=None):
        recorded_text["model"] = model
        return True

    def mock_run_tool(provider=None, print_fn=print, model=None):
        recorded_tool["model"] = model
        return True

    monkeypatch.setattr("scripts.gemini_smoke_test.run_text_smoke_test", mock_run_text)
    monkeypatch.setattr("scripts.gemini_smoke_test.run_tool_smoke_test", mock_run_tool)

    # Space-separated --model
    ret = main(["text", "--model", "custom-model-text"])
    assert ret == 0
    assert recorded_text["model"] == "custom-model-text"

    # Equals-separated --model=
    ret = main(["tool", "--model=custom-model-tool"])
    assert ret == 0
    assert recorded_tool["model"] == "custom-model-tool"


def test_cli_model_flag_missing_argument():
    """CLI returns error when --model flag is not followed by a model argument."""
    output: list[str] = []
    ret = main(["text", "--model"], print_fn=output.append)
    assert ret == 1
    assert any("requires a model name" in line for line in output)

    output.clear()
    ret = main(["tool", "--model="], print_fn=output.append)
    assert ret == 1
    assert any("requires a model name" in line for line in output)


def test_cli_model_flag_empty_string_rejected():
    """CLI returns error when --model is passed an empty string."""
    output: list[str] = []
    ret = main(["text", "--model", ""], print_fn=output.append)
    assert ret == 1
    assert any("requires a model name" in line for line in output)


def test_cli_model_flag_whitespace_only_rejected():
    """CLI returns error when --model is passed a whitespace-only string."""
    output: list[str] = []
    ret = main(["text", "--model", "   "], print_fn=output.append)
    assert ret == 1
    assert any("requires a model name" in line for line in output)


def test_smoke_tests_use_shared_timeout_constant():
    """Verify both run_text_smoke_test and run_tool_smoke_test configure DEFAULT_SMOKE_TIMEOUT_SECONDS."""
    # 1. Text smoke test passes DEFAULT_SMOKE_TIMEOUT_SECONDS to active_provider.generate
    mock_resp = LLMResponse(content="PONG", finish_reason=LLMFinishReason.STOP)
    text_provider = MockSmokeProvider([mock_resp])
    success = run_text_smoke_test(provider=text_provider)
    assert success is True
    assert len(text_provider.recorded_calls) == 1
    assert text_provider.recorded_calls[0]["kwargs"].get("timeout_seconds") == DEFAULT_SMOKE_TIMEOUT_SECONDS

    # 2. Tool smoke test passes DEFAULT_SMOKE_TIMEOUT_SECONDS via LLMPlanner to active_provider.generate
    resp_1 = LLMResponse(
        function_calls=(FunctionCall(name="add_integers", arguments={"a": 18, "b": 24}),),
        finish_reason=LLMFinishReason.TOOL_CALL,
    )
    resp_2 = LLMResponse(content="The sum is 42.", finish_reason=LLMFinishReason.STOP)
    tool_provider = MockSmokeProvider([resp_1, resp_2])
    success = run_tool_smoke_test(provider=tool_provider)
    assert success is True
    assert len(tool_provider.recorded_calls) == 2
    for call in tool_provider.recorded_calls:
        assert call["kwargs"].get("timeout_seconds") == DEFAULT_SMOKE_TIMEOUT_SECONDS
