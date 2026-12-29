"""Unit tests for Phase 7, Step 1 LLM data models, protocols, and exceptions."""

from dataclasses import FrozenInstanceError
from typing import Any, Optional, Sequence
import pytest

from shar.llm import (
    FunctionCall,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMFinishReason,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    LLMUsage,
    sanitize_credentials,
)
from shar.tools import ToolSpec


# ---------------------------------------------------------------------------
# 1. Credential Sanitization
# ---------------------------------------------------------------------------


def test_sanitize_credentials_preserves_plain_text():
    text = "GEMINI_API_KEY environment variable is not set."
    assert sanitize_credentials(text) == text


def test_sanitize_credentials_redacts_aiza_key():
    text = "Failed to connect with key AIzaSyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q"
    sanitized = sanitize_credentials(text)
    assert "AIzaSy" not in sanitized
    assert "[REDACTED]" in sanitized


def test_sanitize_credentials_redacts_bearer_token():
    text = "Authorization: Bearer secret-token-abcdef123456"
    sanitized = sanitize_credentials(text)
    assert "secret-token-abcdef123456" not in sanitized
    assert "[REDACTED]" in sanitized


def test_sanitize_credentials_redacts_api_key_assignment():
    text = "Request params: api_key=super_secret_key_12345, model=gemini"
    sanitized = sanitize_credentials(text)
    assert "super_secret_key_12345" not in sanitized
    assert "api_key=[REDACTED]" in sanitized


def test_sanitize_credentials_redacts_json_quoted_keys():
    payload = '{"api_key": "dummy_json_secret", "x-goog-api-key": "xyz9", "status": "ok"}'
    sanitized = sanitize_credentials(payload)
    assert "dummy_json_secret" not in sanitized
    assert "xyz9" not in sanitized
    assert '"api_key": "[REDACTED]"' in sanitized
    assert '"x-goog-api-key": "[REDACTED]"' in sanitized
    assert '"status": "ok"' in sanitized


@pytest.mark.parametrize(
    "token",
    [
        "sk-1234567890abcdef",
        "sk-proj-abc123456789",
        "sk-abcd",
    ],
)
def test_sanitize_credentials_redacts_sk_tokens(token: str):
    sanitized = sanitize_credentials(f"Auth failure using {token} on endpoint")
    assert token not in sanitized
    assert "[REDACTED]" in sanitized


@pytest.mark.parametrize(
    "text,secret",
    [
        ("api_key=abc", "abc"),
        ("password=pw1", "pw1"),
        ("secret: s1", "s1"),
        ("token=t2", "t2"),
        ("Authorization: Bearer xy9", "xy9"),
        ("key=k3", "k3"),
    ],
)
def test_sanitize_credentials_redacts_short_values(text: str, secret: str):
    sanitized = sanitize_credentials(text)
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


@pytest.mark.parametrize(
    "diagnostic",
    [
        "Missing required key: user_id",
        "Token count: 42 tokens",
        '{"api_key": null, "token": "", "status": "ok"}',
        "Authorization: Bearer [REDACTED]",
    ],
)
def test_sanitize_credentials_preserves_legitimate_diagnostics(diagnostic: str):
    assert sanitize_credentials(diagnostic) == diagnostic


# ---------------------------------------------------------------------------
# 2. FunctionCall Tests
# ---------------------------------------------------------------------------


def test_function_call_valid_construction():
    call = FunctionCall(name="get_weather", arguments={"city": "Tokyo"}, call_id="call-001")
    assert call.name == "get_weather"
    assert call.tool_name == "get_weather"
    assert call.arguments == {"city": "Tokyo"}
    assert call.call_id == "call-001"


def test_function_call_empty_arguments_default():
    call = FunctionCall(name="ping")
    assert call.arguments == {}
    assert call.call_id is None


def test_function_call_immutability():
    call = FunctionCall(name="read_file", arguments={"path": "test.txt"})
    with pytest.raises(FrozenInstanceError):
        call.name = "write_file"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        call.arguments = {}  # type: ignore[misc]


def test_function_call_deep_defensive_copy():
    # Verify that mutating outer dict, nested dict, or nested list does not mutate arguments
    orig_args = {
        "user": {"id": 101, "roles": ["viewer", "editor"]},
        "flags": [True, False],
    }
    call = FunctionCall(name="update_user", arguments=orig_args)

    # Mutate source structures
    orig_args["user"]["id"] = 999
    orig_args["user"]["roles"].append("admin")
    orig_args["flags"].append(True)

    # FunctionCall arguments must remain completely unaltered
    assert call.arguments["user"]["id"] == 101
    assert call.arguments["user"]["roles"] == ["viewer", "editor"]
    assert call.arguments["flags"] == [True, False]


def test_function_call_invalid_name():
    with pytest.raises(ValueError, match="non-empty string"):
        FunctionCall(name="")
    with pytest.raises(ValueError, match="non-empty string"):
        FunctionCall(name="   ")
    with pytest.raises(ValueError, match="valid Python identifier"):
        FunctionCall(name="123invalid")
    with pytest.raises(ValueError, match="valid Python identifier"):
        FunctionCall(name="has-dash")
    with pytest.raises(ValueError, match="valid Python identifier"):
        FunctionCall(name="has space")


def test_function_call_invalid_arguments_type():
    with pytest.raises(TypeError, match="must be a dict"):
        FunctionCall(name="valid_tool", arguments=["not", "a", "dict"])  # type: ignore[arg-type]


def test_function_call_non_string_dict_keys():
    with pytest.raises(TypeError, match="Dictionary keys must be strings"):
        FunctionCall(name="valid_tool", arguments={123: "numeric_key"})  # type: ignore[dict-item]


def test_function_call_invalid_call_id():
    with pytest.raises(TypeError, match="call_id must be None or a string"):
        FunctionCall(name="valid_tool", call_id=123)  # type: ignore[arg-type]


def test_function_call_thought_signature():
    sig = "encrypted_thought_signature_token_xyz=="
    call = FunctionCall(
        name="calculate",
        arguments={"x": 10},
        call_id="call-01",
        thought_signature=sig,
    )
    assert call.thought_signature == sig
    assert call.name == "calculate"
    assert call.arguments == {"x": 10}
    # Verify repr suppresses the opaque thought_signature
    assert sig not in repr(call)


def test_function_call_invalid_thought_signature():
    with pytest.raises(TypeError, match="thought_signature must be None or a string"):
        FunctionCall(name="valid_tool", thought_signature=999)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. LLMUsage Tests
# ---------------------------------------------------------------------------


def test_llm_usage_explicit_values():
    usage = LLMUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 30


def test_llm_usage_auto_compute_total():
    usage = LLMUsage(prompt_tokens=15, completion_tokens=25)
    assert usage.total_tokens == 40


def test_llm_usage_immutability():
    usage = LLMUsage(prompt_tokens=5, completion_tokens=5)
    with pytest.raises(FrozenInstanceError):
        usage.total_tokens = 20  # type: ignore[misc]


def test_llm_usage_negative_values():
    with pytest.raises(ValueError, match="prompt_tokens must be a non-negative integer"):
        LLMUsage(prompt_tokens=-1)
    with pytest.raises(ValueError, match="completion_tokens must be a non-negative integer"):
        LLMUsage(completion_tokens=-5)
    with pytest.raises(ValueError, match="total_tokens must be a non-negative integer"):
        LLMUsage(total_tokens=-10)


def test_llm_usage_bool_values_rejected():
    # Python bool is an int subclass; must be explicitly rejected
    with pytest.raises(ValueError, match="prompt_tokens must be a non-negative integer"):
        LLMUsage(prompt_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="completion_tokens must be a non-negative integer"):
        LLMUsage(completion_tokens=False)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. Enums Tests
# ---------------------------------------------------------------------------


def test_llm_role_enum_values():
    assert LLMRole.SYSTEM == "system"
    assert LLMRole.USER == "user"
    assert LLMRole.MODEL == "model"
    assert LLMRole.TOOL == "tool"


def test_llm_finish_reason_enum_values():
    assert LLMFinishReason.STOP == "stop"
    assert LLMFinishReason.TOOL_CALL == "tool_call"
    assert LLMFinishReason.MAX_TOKENS == "max_tokens"
    assert LLMFinishReason.SAFETY == "safety"
    assert LLMFinishReason.ERROR == "error"
    assert LLMFinishReason.UNKNOWN == "unknown"


# ---------------------------------------------------------------------------
# 5. LLMResponse Tests
# ---------------------------------------------------------------------------


def test_llm_response_text_only():
    resp = LLMResponse(content="The answer is 42.", finish_reason=LLMFinishReason.STOP)
    assert resp.content == "The answer is 42."
    assert resp.has_function_calls is False
    assert resp.function_calls == ()
    assert resp.finish_reason == LLMFinishReason.STOP
    assert resp.thought is None
    assert resp.usage is None
    assert resp.raw_metadata == {}


def test_llm_response_function_call_only():
    call = FunctionCall(name="calculator", arguments={"expr": "6 * 7"})
    resp = LLMResponse(
        content=None,
        function_calls=(call,),
        finish_reason=LLMFinishReason.TOOL_CALL,
        thought="Calculating expression",
    )
    assert resp.content is None
    assert resp.has_function_calls is True
    assert len(resp.function_calls) == 1
    assert resp.function_calls[0].name == "calculator"
    assert resp.thought == "Calculating expression"
    assert resp.finish_reason == LLMFinishReason.TOOL_CALL


def test_llm_response_full_envelope():
    call = FunctionCall(name="lookup", arguments={"q": "sharks"})
    usage = LLMUsage(prompt_tokens=50, completion_tokens=25)
    resp = LLMResponse(
        content="I will look that up.",
        function_calls=[call],
        finish_reason=LLMFinishReason.TOOL_CALL,
        thought="Need more context",
        usage=usage,
        raw_metadata={"model_version": "gemini-3.8-flash", "latency_ms": 120},
    )
    assert resp.has_function_calls is True
    assert isinstance(resp.function_calls, tuple)
    assert resp.usage.total_tokens == 75
    assert resp.raw_metadata["model_version"] == "gemini-3.8-flash"


def test_llm_response_metadata_credential_redaction():
    meta = {
        "model": "gemini-3.8-flash",
        "api_key": "AIzaSySensitiveKey1234567890123456789",
        "authorization": "Bearer token_xyz",
        "nested": {"status": "ok"},
    }
    resp = LLMResponse(content="Done", raw_metadata=meta)
    assert resp.raw_metadata["model"] == "gemini-3.8-flash"
    assert resp.raw_metadata["api_key"] == "[REDACTED]"
    assert resp.raw_metadata["authorization"] == "[REDACTED]"
    assert resp.raw_metadata["nested"] == {"status": "ok"}


def test_llm_response_immutability():
    resp = LLMResponse(content="Immutable test")
    with pytest.raises(FrozenInstanceError):
        resp.content = "Changed"  # type: ignore[misc]


def test_llm_response_invalid_fields():
    with pytest.raises(TypeError, match="finish_reason must be an LLMFinishReason"):
        LLMResponse(content="Hi", finish_reason="stop")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="content must be None or a string"):
        LLMResponse(content=123)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="thought must be None or a string"):
        LLMResponse(thought=456)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="usage must be None or an LLMUsage"):
        LLMResponse(usage={"prompt_tokens": 10})  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="function_calls items must be FunctionCall instances"):
        LLMResponse(function_calls=["not_a_call"])  # type: ignore[list-item]

    with pytest.raises(TypeError, match="function_calls must be a sequence of FunctionCall instances"):
        LLMResponse(function_calls=123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 6. LLMMessage Tests
# ---------------------------------------------------------------------------


def test_llm_message_valid_construction():
    msg = LLMMessage(role=LLMRole.USER, content="Hello assistant")
    assert msg.role == LLMRole.USER
    assert msg.content == "Hello assistant"
    assert msg.function_calls == ()
    assert msg.tool_call_id is None


def test_llm_message_with_function_calls():
    call = FunctionCall(name="fetch", arguments={"url": "https://example.com"})
    msg = LLMMessage(role=LLMRole.MODEL, function_calls=[call])
    assert msg.role == LLMRole.MODEL
    assert msg.content is None
    assert len(msg.function_calls) == 1
    assert msg.function_calls[0].name == "fetch"


def test_llm_message_tool_response():
    msg = LLMMessage(
        role=LLMRole.TOOL,
        content='{"status": 200, "data": "ok"}',
        tool_call_id="call-456",
    )
    assert msg.role == LLMRole.TOOL
    assert msg.tool_call_id == "call-456"


def test_llm_message_empty_rejected():
    with pytest.raises(ValueError, match="must have non-empty content or at least one function call"):
        LLMMessage(role=LLMRole.USER, content=None, function_calls=())


def test_llm_message_invalid_role():
    with pytest.raises(TypeError, match="role must be an LLMRole"):
        LLMMessage(role="user", content="Hi")  # type: ignore[arg-type]


def test_llm_message_invalid_function_call():
    with pytest.raises(TypeError, match="function_calls items must be FunctionCall instances"):
        LLMMessage(role=LLMRole.MODEL, function_calls=["invalid"])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# 7. Exception Hierarchy Tests
# ---------------------------------------------------------------------------


def test_llm_error_base():
    err = LLMError("General failure", provider="test_provider")
    assert isinstance(err, Exception)
    assert err.message == "General failure"
    assert err.provider == "test_provider"
    assert str(err) == "General failure"


def test_llm_provider_error():
    err = LLMProviderError("Upstream service unavailable", provider="gemini", status_code=503)
    assert isinstance(err, LLMError)
    assert err.status_code == 503
    assert err.provider == "gemini"


def test_llm_timeout_error():
    err = LLMTimeoutError("Request timed out", provider="gemini", timeout_seconds=5.0)
    assert isinstance(err, LLMError)
    assert err.timeout_seconds == 5.0
    assert err.provider == "gemini"


def test_llm_rate_limit_error():
    err = LLMRateLimitError("Quota exceeded", provider="gemini", retry_after_seconds=30.0)
    assert isinstance(err, LLMError)
    assert err.retry_after_seconds == 30.0


def test_llm_authentication_error_sanitizes_message():
    err = LLMAuthenticationError(
        "Invalid API key: api_key=AIzaSySecretKey12345678901234567890123",
        provider="gemini",
    )
    assert isinstance(err, LLMError)
    assert "AIzaSy" not in str(err)
    assert "AIzaSy" not in err.raw_message
    assert "[REDACTED]" in str(err)
    assert "[REDACTED]" in err.raw_message


def test_llm_error_sanitizes_raw_message_for_all_secret_forms():
    raw = 'Provider failed with {"api_key": "short1"}, sk-dummy-err-001, and password=pw1'
    err = LLMError(raw, provider="gemini")
    for forbidden in ("short1", "sk-dummy-err-001", "pw1"):
        assert forbidden not in str(err)
        assert forbidden not in err.message
        assert forbidden not in err.raw_message
    assert "[REDACTED]" in err.raw_message


def test_llm_configuration_error():
    err = LLMConfigurationError("Invalid model parameter: temperature must be >= 0.0")
    assert isinstance(err, LLMError)
    assert "temperature must be >= 0.0" in err.message


def test_llm_response_format_error_sanitizes_raw_response():
    raw_payload = '{"error": "bad json", "auth": "Bearer secret_token_xyz123"}'
    err = LLMResponseFormatError(
        "Could not parse JSON",
        provider="gemini",
        raw_response=raw_payload,
    )
    assert isinstance(err, LLMError)
    assert "secret_token_xyz123" not in str(err.raw_response)
    assert "[REDACTED]" in str(err.raw_response)


# ---------------------------------------------------------------------------
# 8. LLMProvider Protocol Conformance
# ---------------------------------------------------------------------------


def test_llm_provider_protocol_conformance():
    class DummyProvider:
        @property
        def provider_name(self) -> str:
            return "dummy"

        @property
        def model_name(self) -> str:
            return "dummy-model"

        def generate(
            self,
            messages: Sequence[LLMMessage],
            tools: Sequence[ToolSpec] = (),
            system_instruction: Optional[str] = None,
            temperature: Optional[float] = None,
            max_output_tokens: Optional[int] = None,
            timeout_seconds: Optional[float] = None,
        ) -> LLMResponse:
            return LLMResponse(content="Dummy response")

    provider = DummyProvider()
    assert isinstance(provider, LLMProvider)
    resp = provider.generate([LLMMessage(role=LLMRole.USER, content="Hello")])
    assert resp.content == "Dummy response"


def test_llm_provider_protocol_incomplete_rejected():
    class MissingGenerateProvider:
        @property
        def provider_name(self) -> str:
            return "incomplete"

        @property
        def model_name(self) -> str:
            return "incomplete-model"

    assert not isinstance(MissingGenerateProvider(), LLMProvider)
