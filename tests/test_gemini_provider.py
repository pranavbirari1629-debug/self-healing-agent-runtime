"""Unit tests for Phase 7, Step 3 GeminiProvider in shar.llm.gemini."""

import json
import os
import socket
from typing import Any, Optional
import urllib.error
import urllib.request
import pytest

from shar.agent import Agent, AgentStatus
from shar.llm import (
    DEFAULT_GEMINI_MODEL,
    FunctionCall,
    GeminiProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMFinishReason,
    LLMMessage,
    LLMPlanner,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    LLMUsage,
)
from shar.orchestrator import RecoveryOrchestrator
from shar.tools import (
    ToolExecutionResult,
    ToolOrchestratorBridge,
    ToolParameter,
    ToolRegistry,
    ToolSpec,
)


# ---------------------------------------------------------------------------
# Test Helpers: Mock Transport
# ---------------------------------------------------------------------------


class MockTransport:
    """Mock HTTP transport for deterministic testing without network calls."""

    def __init__(
        self,
        status_code: int = 200,
        headers: Optional[dict[str, str]] = None,
        body: bytes = b"{}",
        error: Optional[Exception] = None,
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {"content-type": "application/json"}
        self.body = body
        self.error = error
        self.recorded_requests: list[urllib.request.Request] = []
        self.recorded_timeouts: list[Optional[float]] = []

    def __call__(
        self, request: urllib.request.Request, timeout: Optional[float]
    ) -> tuple[int, dict[str, str], bytes]:
        self.recorded_requests.append(request)
        self.recorded_timeouts.append(timeout)
        if self.error:
            raise self.error
        return self.status_code, self.headers, self.body


@pytest.fixture
def dummy_key() -> str:
    return "AIzaSyTestDummyKey123456789012345678901"


@pytest.fixture
def sample_tool() -> ToolSpec:
    return ToolSpec(
        name="add_numbers",
        description="Adds two integers",
        callable=lambda a, b: a + b,
        parameters=(
            ToolParameter(name="a", type=int, description="First integer"),
            ToolParameter(name="b", type=int, description="Second integer"),
        ),
        is_idempotent=True,
    )


# ---------------------------------------------------------------------------
# 1. API Key & Initialization
# ---------------------------------------------------------------------------


def test_gemini_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMAuthenticationError, match="GEMINI_API_KEY is not set or empty"):
        GeminiProvider(api_key=None)

    with pytest.raises(LLMAuthenticationError, match="GEMINI_API_KEY is not set or empty"):
        GeminiProvider(api_key="   ")


def test_gemini_resolves_key_from_env(monkeypatch, dummy_key):
    monkeypatch.setenv("GEMINI_API_KEY", dummy_key)
    provider = GeminiProvider()
    assert provider._api_key == dummy_key
    assert provider.provider_name == "gemini"
    assert provider.model_name == "gemini-3.8-flash"


def test_gemini_default_model_is_gemini_3_8_flash(monkeypatch, dummy_key):
    monkeypatch.setenv("GEMINI_API_KEY", dummy_key)
    provider = GeminiProvider()
    assert provider.model_name == "gemini-3.8-flash"
    assert provider.model_name == DEFAULT_GEMINI_MODEL
    assert DEFAULT_GEMINI_MODEL == "gemini-3.8-flash"


def test_gemini_explicit_key_and_model(dummy_key):
    provider = GeminiProvider(model="gemini-1.5-pro", api_key=dummy_key)
    assert provider.model_name == "gemini-1.5-pro"
    assert provider._api_key == dummy_key


def test_gemini_conforms_to_llm_provider_protocol(dummy_key):
    provider = GeminiProvider(api_key=dummy_key)
    assert isinstance(provider, LLMProvider)


def test_gemini_api_key_never_in_url(dummy_key):
    transport = MockTransport(
        body=json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Hello"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode("utf-8")
    )
    provider = GeminiProvider(api_key=dummy_key, transport=transport)
    provider.generate([LLMMessage(role=LLMRole.USER, content="Hi")])

    req = transport.recorded_requests[0]
    # Invariant: API key MUST NOT appear in request URL!
    assert dummy_key not in req.full_url
    assert "key=" not in req.full_url

    # Invariant: API key MUST be sent in header
    assert req.headers["X-goog-api-key"] == dummy_key


# ---------------------------------------------------------------------------
# 2. Successful Text Response
# ---------------------------------------------------------------------------


def test_gemini_successful_text_response(dummy_key):
    response_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Paris is the capital of France."}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 8,
            "candidatesTokenCount": 7,
            "totalTokenCount": 15,
        },
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate([LLMMessage(role=LLMRole.USER, content="Capital of France?")])

    assert resp.content == "Paris is the capital of France."
    assert resp.finish_reason == LLMFinishReason.STOP
    assert resp.has_function_calls is False
    assert resp.function_calls == ()
    assert resp.usage is not None
    assert resp.usage.prompt_tokens == 8
    assert resp.usage.completion_tokens == 7
    assert resp.usage.total_tokens == 15


# ---------------------------------------------------------------------------
# 3. Successful Function Call Response & FinishReason Invariant
# ---------------------------------------------------------------------------


def test_gemini_successful_function_call_response(dummy_key, sample_tool):
    response_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "add_numbers",
                                "args": {"a": 10, "b": 25},
                            }
                        }
                    ],
                    "role": "model",
                },
                # Even if Gemini reports finishReason: STOP, presence of functionCall MUST be TOOL_CALL
                "finishReason": "STOP",
            }
        ]
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate(
        messages=[LLMMessage(role=LLMRole.USER, content="Add 10 and 25")],
        tools=[sample_tool],
    )

    assert resp.has_function_calls is True
    assert len(resp.function_calls) == 1
    call = resp.function_calls[0]
    assert call.name == "add_numbers"
    assert call.arguments == {"a": 10, "b": 25}
    # Critical security invariant: do not confuse function call with normal STOP
    assert resp.finish_reason == LLMFinishReason.TOOL_CALL


def test_gemini_thought_signature_parsing(dummy_key, sample_tool):
    test_sig = "opaque_gemini_thought_sig_abc123=="
    response_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "add_numbers",
                                "args": {"a": 10, "b": 25},
                            },
                            "thoughtSignature": test_sig,
                        }
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate(
        messages=[LLMMessage(role=LLMRole.USER, content="Add 10 and 25")],
        tools=[sample_tool],
    )

    assert resp.has_function_calls is True
    call = resp.function_calls[0]
    assert call.thought_signature == test_sig


def test_gemini_thought_signature_snake_case_parsing(dummy_key, sample_tool):
    test_sig = "opaque_gemini_snake_sig_456=="
    response_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "add_numbers",
                                "args": {"a": 10, "b": 25},
                            },
                            "thought_signature": test_sig,
                        }
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate(
        messages=[LLMMessage(role=LLMRole.USER, content="Add 10 and 25")],
        tools=[sample_tool],
    )

    assert resp.has_function_calls is True
    call = resp.function_calls[0]
    assert call.thought_signature == test_sig


def test_gemini_thought_signature_serialized_in_outbound_request(dummy_key):
    test_sig = "outbound_thought_sig_test_789=="
    transport = MockTransport(
        body=json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Done"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode("utf-8")
    )
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    # Multi-turn messages: User -> Model (with thought_signature) -> Tool Response
    messages = [
        LLMMessage(role=LLMRole.USER, content="Compute sum"),
        LLMMessage(
            role=LLMRole.MODEL,
            function_calls=(
                FunctionCall(
                    name="add_numbers",
                    arguments={"a": 1, "b": 2},
                    thought_signature=test_sig,
                ),
            ),
        ),
        LLMMessage(
            role=LLMRole.TOOL,
            content='{"output": 3}',
            tool_call_id="add_numbers",
        ),
    ]

    provider.generate(messages=messages)

    assert len(transport.recorded_requests) == 1
    req = transport.recorded_requests[0]
    req_body = json.loads(req.data.decode("utf-8"))

    # Verify model turn part in outbound JSON
    contents = req_body["contents"]
    model_turn = next(c for c in contents if c["role"] == "model")
    fc_part = next(p for p in model_turn["parts"] if "functionCall" in p)
    assert fc_part["thoughtSignature"] == test_sig
    assert fc_part["functionCall"]["name"] == "add_numbers"
    assert fc_part["functionCall"]["args"] == {"a": 1, "b": 2}


# ---------------------------------------------------------------------------
# 4. Finish Reason Mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gemini_reason,expected_shar_reason",
    [
        ("STOP", LLMFinishReason.STOP),
        ("MAX_TOKENS", LLMFinishReason.MAX_TOKENS),
        ("SAFETY", LLMFinishReason.SAFETY),
        ("RECITATION", LLMFinishReason.SAFETY),
        ("OTHER", LLMFinishReason.UNKNOWN),
    ],
)
def test_gemini_finish_reason_mapping(dummy_key, gemini_reason, expected_shar_reason):
    response_payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Content"}], "role": "model"},
                "finishReason": gemini_reason,
            }
        ]
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate([LLMMessage(role=LLMRole.USER, content="Prompt")])
    assert resp.finish_reason == expected_shar_reason


def test_gemini_prompt_blocked_by_safety(dummy_key):
    response_payload = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "candidates": [],
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate([LLMMessage(role=LLMRole.USER, content="Harmful prompt")])
    assert resp.finish_reason == LLMFinishReason.SAFETY
    assert "Prompt blocked by safety filter" in resp.thought


# ---------------------------------------------------------------------------
# 5. Tool Schema Conversion
# ---------------------------------------------------------------------------


def test_gemini_tool_schema_conversion(dummy_key):
    tools = [
        ToolSpec(
            name="search",
            description="Searches documents",
            callable=lambda query, max_results=10: [],
            parameters=(
                ToolParameter(name="query", type=str, description="Search terms"),
                ToolParameter(name="max_results", type=int, required=False, default=10),
            ),
        )
    ]
    transport = MockTransport(
        body=json.dumps(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "ok"}], "role": "model"}, "finishReason": "STOP"}
                ]
            }
        ).encode("utf-8")
    )
    provider = GeminiProvider(api_key=dummy_key, transport=transport)
    provider.generate([LLMMessage(role=LLMRole.USER, content="Search")], tools=tools)

    req = transport.recorded_requests[0]
    payload = json.loads(req.data.decode("utf-8"))

    assert "tools" in payload
    decls = payload["tools"][0]["function_declarations"]
    assert len(decls) == 1
    decl = decls[0]
    assert decl["name"] == "search"
    assert decl["description"] == "Searches documents"
    assert decl["parameters"]["type"] == "OBJECT"
    assert decl["parameters"]["properties"]["query"] == {
        "type": "STRING",
        "description": "Search terms",
    }
    assert decl["parameters"]["properties"]["max_results"] == {"type": "INTEGER"}
    assert decl["parameters"]["required"] == ["query"]


def test_gemini_unsupported_parameter_type_rejected(dummy_key):
    class CustomObj:
        pass

    tools = [
        ToolSpec(
            name="bad_tool",
            description="Unsupported param",
            callable=lambda obj: None,
            parameters=(ToolParameter(name="obj", type=CustomObj),),  # type: ignore[arg-type]
        )
    ]
    provider = GeminiProvider(api_key=dummy_key, transport=MockTransport())
    with pytest.raises(LLMConfigurationError, match="Unsupported parameter type 'CustomObj'"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Run")], tools=tools)


# ---------------------------------------------------------------------------
# 6. HTTP Error Code Mapping
# ---------------------------------------------------------------------------


def test_gemini_http_401_authentication_error(dummy_key):
    err_body = json.dumps({"error": {"message": "API key not valid. Please pass a valid API key."}}).encode("utf-8")
    transport = MockTransport(status_code=401, body=err_body)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMAuthenticationError, match="authentication failed \\(HTTP 401\\)"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_http_403_authentication_error(dummy_key):
    err_body = json.dumps({"error": {"message": "Permission denied."}}).encode("utf-8")
    transport = MockTransport(status_code=403, body=err_body)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMAuthenticationError, match="authentication failed \\(HTTP 403\\)"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_http_429_rate_limit_error(dummy_key):
    err_body = json.dumps({"error": {"message": "Resource has been exhausted (e.g. check quota)."}}).encode("utf-8")
    headers = {"retry-after": "45"}
    transport = MockTransport(status_code=429, headers=headers, body=err_body)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMRateLimitError) as exc_info:
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])

    assert exc_info.value.retry_after_seconds == 45.0
    assert "rate limit exceeded" in str(exc_info.value)


def test_gemini_http_400_bad_request_configuration_error(dummy_key):
    err_body = json.dumps({"error": {"message": "Invalid temperature parameter value"}}).encode("utf-8")
    transport = MockTransport(status_code=400, body=err_body)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMConfigurationError, match="bad request \\(HTTP 400\\)"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_http_500_provider_error(dummy_key):
    err_body = json.dumps({"error": {"message": "Internal error encountered"}}).encode("utf-8")
    transport = MockTransport(status_code=500, body=err_body)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])

    assert exc_info.value.status_code == 500
    assert "server error (HTTP 500)" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 7. Timeouts & Connection Failures
# ---------------------------------------------------------------------------


def test_gemini_timeout_error(dummy_key):
    error = socket.timeout("timed out")
    transport = MockTransport(error=error)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMTimeoutError, match="timed out"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")], timeout_seconds=5.0)


def test_gemini_connection_error(dummy_key):
    error = urllib.error.URLError("Connection refused")
    transport = MockTransport(error=error)
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMProviderError, match="connection error"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


# ---------------------------------------------------------------------------
# 8. Malformed & Unexpected Response Shapes
# ---------------------------------------------------------------------------


def test_gemini_invalid_json_response(dummy_key):
    transport = MockTransport(body=b"<html>502 Bad Gateway</html>")
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMResponseFormatError, match="Invalid JSON returned"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_missing_candidates_field(dummy_key):
    transport = MockTransport(body=b'{"other_field": 123}')
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMResponseFormatError, match="missing 'candidates' field"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_empty_candidates_list(dummy_key):
    transport = MockTransport(body=b'{"candidates": []}')
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMResponseFormatError, match="empty 'candidates' list"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_missing_content_in_candidate(dummy_key):
    transport = MockTransport(body=b'{"candidates": [{"finishReason": "STOP"}]}')
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMResponseFormatError, match="missing 'content' object"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


def test_gemini_malformed_function_call_shape(dummy_key):
    # functionCall missing name
    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [{"functionCall": {"args": {"x": 1}}}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }
    transport = MockTransport(body=json.dumps(payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    with pytest.raises(LLMResponseFormatError, match="Missing or invalid function name"):
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])


# ---------------------------------------------------------------------------
# 9. Response Size Limits & Credential Hygiene
# ---------------------------------------------------------------------------


def test_gemini_response_size_limit_exceeded(dummy_key):
    oversized_body = b"X" * 2000
    # Provider configured with 1024 bytes max
    provider = GeminiProvider(api_key=dummy_key, max_response_bytes=1024)

    # Mock default transport via urllib request
    req = urllib.request.Request("https://example.com")
    with pytest.raises(LLMResponseFormatError, match="exceeded max body size"):
        # Calling default transport logic with oversized body
        from shar.llm.gemini import _default_transport

        class FakeHTTPResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def getcode(self):
                return 200

            headers = {}

            def read(self, amt):
                return oversized_body[:amt]

        import unittest.mock
        with unittest.mock.patch("urllib.request.urlopen", return_value=FakeHTTPResponse()):
            _default_transport(req, timeout=1.0, max_bytes=1024)


def test_gemini_api_key_redacted_in_exceptions(dummy_key):
    secret_key = "AIzaSySecretApiKey1234567890123456789012"
    err_body = f'{{"error": {{"message": "Failed with api_key={secret_key}"}}}}'.encode("utf-8")
    transport = MockTransport(status_code=400, body=err_body)
    provider = GeminiProvider(api_key=secret_key, transport=transport)

    with pytest.raises(LLMConfigurationError) as exc_info:
        provider.generate([LLMMessage(role=LLMRole.USER, content="Test")])

    err_str = str(exc_info.value)
    assert secret_key not in err_str
    assert "[REDACTED]" in err_str


# ---------------------------------------------------------------------------
# 10. End-to-End Agent Integration with GeminiProvider
# ---------------------------------------------------------------------------


def test_agent_integration_with_gemini_provider(dummy_key, sample_tool):
    registry = ToolRegistry()
    registry.register(sample_tool)
    fast_orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=fast_orchestrator)

    # 2 responses from Gemini:
    # 1: tool call to add_numbers(a=20, b=30) with thoughtSignature
    # 2: text completion "50"
    e2e_sig = "opaque_gemini_thought_sig_e2e_999=="
    gemini_resp_1 = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "add_numbers",
                                "args": {"a": 20, "b": 30},
                            },
                            "thoughtSignature": e2e_sig,
                        }
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }
    gemini_resp_2 = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "The sum is 50."}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }

    call_count = 0
    recorded_requests: list[urllib.request.Request] = []

    def sequential_transport(req, timeout):
        nonlocal call_count
        call_count += 1
        recorded_requests.append(req)
        body = json.dumps(gemini_resp_1 if call_count == 1 else gemini_resp_2).encode("utf-8")
        return 200, {"content-type": "application/json"}, body

    gemini_provider = GeminiProvider(
        api_key=dummy_key,
        transport=sequential_transport,
    )
    planner = LLMPlanner(provider=gemini_provider)
    agent = Agent(bridge=bridge, planner=planner)

    result = agent.run(goal="Add 20 and 30")

    assert result.status == AgentStatus.COMPLETED
    assert result.is_success is True
    assert result.output == "The sum is 50."
    assert result.total_steps == 2
    assert result.total_tool_calls == 1
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.output == 50

    # Critical regression check: inspect second outbound request
    # Assert that the exact thought signature from turn 1 response was preserved and sent back in turn 2
    assert len(recorded_requests) == 2
    req2_body = json.loads(recorded_requests[1].data.decode("utf-8"))
    model_turn = next(c for c in req2_body["contents"] if c["role"] == "model")
    fc_part = next(p for p in model_turn["parts"] if "functionCall" in p)
    assert fc_part["thoughtSignature"] == e2e_sig
    assert fc_part["functionCall"]["name"] == "add_numbers"
    assert fc_part["functionCall"]["args"] == {"a": 20, "b": 30}


# ---------------------------------------------------------------------------
# 10. Hardening Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_model",
    [
        "bad/model",
        "gemini?key=x",
        "../admin",
        "gemini#frag",
        "model with space",
    ],
)
def test_gemini_rejects_invalid_model_identifiers(dummy_key, bad_model):
    with pytest.raises(ValueError, match="valid URL-safe identifier"):
        GeminiProvider(model=bad_model, api_key=dummy_key)


def test_gemini_combines_system_instruction_and_system_messages(dummy_key):
    transport = MockTransport(
        body=json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Done"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode("utf-8")
    )
    provider = GeminiProvider(api_key=dummy_key, transport=transport)
    messages = [
        LLMMessage(role=LLMRole.SYSTEM, content="Message-level system rule."),
        LLMMessage(role=LLMRole.USER, content="Hello"),
    ]

    provider.generate(messages=messages, system_instruction="Top-level system rule.")

    req_body = json.loads(transport.recorded_requests[0].data.decode("utf-8"))
    sys_text = req_body["system_instruction"]["parts"][0]["text"]
    assert "Top-level system rule." in sys_text
    assert "Message-level system rule." in sys_text


def test_gemini_separates_thought_parts_from_content(dummy_key):
    response_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Step-by-step internal reasoning.", "thought": True},
                        {"text": "Final answer is 42."},
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }
    transport = MockTransport(body=json.dumps(response_payload).encode("utf-8"))
    provider = GeminiProvider(api_key=dummy_key, transport=transport)

    resp = provider.generate([LLMMessage(role=LLMRole.USER, content="Compute")])

    assert resp.content == "Final answer is 42."
    assert resp.thought == "Step-by-step internal reasoning."


def test_gemini_tool_turn_resolves_call_id_to_function_name(dummy_key):
    transport = MockTransport(
        body=json.dumps(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "3"}], "role": "model"},
                        "finishReason": "STOP",
                    }
                ]
            }
        ).encode("utf-8")
    )
    provider = GeminiProvider(api_key=dummy_key, transport=transport)
    messages = [
        LLMMessage(role=LLMRole.USER, content="Add 1 and 2"),
        LLMMessage(
            role=LLMRole.MODEL,
            function_calls=(
                FunctionCall(
                    name="add_numbers",
                    arguments={"a": 1, "b": 2},
                    call_id="call-99",
                ),
            ),
        ),
        LLMMessage(
            role=LLMRole.TOOL,
            content='{"output": 3}',
            tool_call_id="call-99",
        ),
    ]

    provider.generate(messages=messages)

    req_body = json.loads(transport.recorded_requests[0].data.decode("utf-8"))
    tool_turn = req_body["contents"][-1]
    assert tool_turn["parts"][0]["functionResponse"]["name"] == "add_numbers"
