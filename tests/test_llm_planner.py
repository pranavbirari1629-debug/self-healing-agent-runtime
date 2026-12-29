"""Unit and integration tests for Phase 7, Step 2 LLMPlanner in shar.llm.planner."""

from typing import Any, Optional, Sequence
import pytest

from shar.agent import (
    Agent,
    AgentAction,
    AgentActionType,
    AgentResult,
    AgentStatus,
    AgentStep,
)
from shar.llm import (
    FunctionCall,
    LLMAuthenticationError,
    LLMError,
    LLMFinishReason,
    LLMMessage,
    LLMPlanner,
    LLMProvider,
    LLMProviderError,
    LLMResponse,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    LLMUsage,
)
from shar.orchestrator import RecoveryOrchestrator
from shar.tools import (
    ToolExecutionResult,
    ToolExecutionStatus,
    ToolOrchestratorBridge,
    ToolParameter,
    ToolRegistry,
    ToolSpec,
)


# ---------------------------------------------------------------------------
# Test Helpers: MockLLMProvider
# ---------------------------------------------------------------------------


class MockLLMProvider:
    """Mock LLMProvider implementing the protocol for deterministic testing."""

    def __init__(self, responses: Optional[list[LLMResponse | Exception]] = None) -> None:
        self._responses: list[LLMResponse | Exception] = list(responses or [])
        self.recorded_calls: list[dict[str, Any]] = []

    @property
    def provider_name(self) -> str:
        return "mock-provider"

    @property
    def model_name(self) -> str:
        return "mock-model"

    def enqueue(self, item: LLMResponse | Exception) -> None:
        self._responses.append(item)

    def generate(
        self,
        messages: Sequence[LLMMessage],
        tools: Sequence[ToolSpec] = (),
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> LLMResponse:
        self.recorded_calls.append(
            {
                "messages": tuple(messages),
                "tools": tuple(tools),
                "system_instruction": system_instruction,
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
                "timeout_seconds": timeout_seconds,
            }
        )

        if not self._responses:
            return LLMResponse(content="Default mock response")

        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def sample_tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="multiply",
            description="Multiplies two numbers",
            callable=lambda a, b: a * b,
            parameters=(
                ToolParameter(name="a", type=int),
                ToolParameter(name="b", type=int),
            ),
            is_idempotent=True,
        ),
        ToolSpec(
            name="greet",
            description="Greets a user",
            callable=lambda name, title="Friend": f"Hello, {title} {name}!",
            parameters=(
                ToolParameter(name="name", type=str),
                ToolParameter(name="title", type=str, required=False, default="Friend"),
            ),
            is_idempotent=True,
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Constructor Validation
# ---------------------------------------------------------------------------


def test_planner_constructor_valid():
    provider = MockLLMProvider()
    planner = LLMPlanner(
        provider=provider,
        temperature=0.0,
        max_history_steps=5,
        max_tool_output_chars=500,
        timeout_seconds=10.0,
    )
    assert planner._provider is provider
    assert planner._temperature == 0.0
    assert planner._max_history_steps == 5
    assert planner._max_tool_output_chars == 500
    assert planner._timeout_seconds == 10.0


def test_planner_constructor_invalid_provider():
    with pytest.raises(TypeError, match="callable generate"):
        LLMPlanner(provider="not-a-provider")  # type: ignore[arg-type]


def test_planner_constructor_invalid_temperature():
    provider = MockLLMProvider()
    with pytest.raises(ValueError, match="temperature"):
        LLMPlanner(provider=provider, temperature=-0.5)
    with pytest.raises(ValueError, match="temperature"):
        LLMPlanner(provider=provider, temperature=True)  # type: ignore[arg-type]


def test_planner_constructor_invalid_max_history():
    provider = MockLLMProvider()
    with pytest.raises(ValueError, match="max_history_steps"):
        LLMPlanner(provider=provider, max_history_steps=0)
    with pytest.raises(ValueError, match="max_history_steps"):
        LLMPlanner(provider=provider, max_history_steps=False)  # type: ignore[arg-type]


def test_planner_constructor_invalid_max_tool_output_chars():
    provider = MockLLMProvider()
    with pytest.raises(ValueError, match="max_tool_output_chars"):
        LLMPlanner(provider=provider, max_tool_output_chars=50)


def test_planner_constructor_invalid_timeout():
    provider = MockLLMProvider()
    with pytest.raises(ValueError, match="timeout_seconds"):
        LLMPlanner(provider=provider, timeout_seconds=0)
    with pytest.raises(ValueError, match="timeout_seconds"):
        LLMPlanner(provider=provider, timeout_seconds=-5.0)


# ---------------------------------------------------------------------------
# 2. Valid Tool Call Mapping
# ---------------------------------------------------------------------------


def test_planner_valid_tool_call_mapping(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="multiply", arguments={"a": 6, "b": 7}),
                ),
                thought="Need to compute product of 6 and 7",
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Calculate 6 * 7", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.TOOL_CALL
    assert action.tool_name == "multiply"
    assert action.arguments == {"a": 6, "b": 7}
    assert action.thought == "Need to compute product of 6 and 7"

    # Confirm recorded call captured parameters
    assert len(provider.recorded_calls) == 1
    call = provider.recorded_calls[0]
    assert call["messages"][0].content == "Goal: Calculate 6 * 7"
    assert len(call["tools"]) == 2


def test_planner_does_not_execute_tool(sample_tools: list[ToolSpec]):
    executed = False

    def tracking_mult(a, b):
        nonlocal executed
        executed = True
        return a * b

    tools = [
        ToolSpec(
            name="multiply",
            description="mult",
            callable=tracking_mult,
            parameters=(
                ToolParameter(name="a", type=int),
                ToolParameter(name="b", type=int),
            ),
        )
    ]
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(FunctionCall(name="multiply", arguments={"a": 3, "b": 4}),)
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Multiply", available_tools=tools, history=())

    assert action.action_type == AgentActionType.TOOL_CALL
    # Invariant: Planner MUST NOT execute tools itself!
    assert executed is False


def test_planner_preserves_thought_signature_and_call_id(sample_tools: list[ToolSpec]):
    sig = "sig_continuation_abc123=="
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(
                        name="multiply",
                        arguments={"a": 3, "b": 4},
                        call_id="call-42",
                        thought_signature=sig,
                    ),
                )
            ),
            LLMResponse(content="Product is 12"),
        ]
    )
    planner = LLMPlanner(provider=provider)

    # Step 1: plan tool call
    action = planner.plan(goal="Multiply", available_tools=sample_tools, history=())
    assert action.action_type == AgentActionType.TOOL_CALL
    assert action.call_id == "call-42"
    assert action.thought_signature == sig

    # Step 2: history reconstruction with step
    step = AgentStep(
        step_number=1,
        action=action,
        tool_result=ToolExecutionResult(
            tool_name="multiply",
            status=ToolExecutionStatus.SUCCESS,
            output=12,
            is_success=True,
        ),
    )
    action2 = planner.plan(goal="Multiply", available_tools=sample_tools, history=(step,))
    assert action2.action_type == AgentActionType.FINISH

    # Verify provider received the reconstructed message with signature intact
    assert len(provider.recorded_calls) == 2
    step2_messages = provider.recorded_calls[1]["messages"]
    model_msg = next(m for m in step2_messages if m.role == LLMRole.MODEL and m.function_calls)
    assert len(model_msg.function_calls) == 1
    reconstructed_fc = model_msg.function_calls[0]
    assert reconstructed_fc.call_id == "call-42"
    assert reconstructed_fc.thought_signature == sig


# ---------------------------------------------------------------------------
# 3. Valid Completion (FINISH)
# ---------------------------------------------------------------------------


def test_planner_valid_text_completion():
    provider = MockLLMProvider([LLMResponse(content="The final answer is 42.")])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="What is 42?", available_tools=(), history=())

    assert action.action_type == AgentActionType.FINISH
    assert action.output == "The final answer is 42."


def test_planner_valid_json_completion():
    provider = MockLLMProvider(
        [LLMResponse(content='{"output": {"status": "ok", "count": 10}}')]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Get count", available_tools=(), history=())

    assert action.action_type == AgentActionType.FINISH
    assert action.output == {"status": "ok", "count": 10}


@pytest.mark.parametrize(
    "fenced_payload,expected_output",
    [
        (
            '```json\n{"output": {"status": "ok", "count": 10}}\n```',
            {"status": "ok", "count": 10},
        ),
        (
            '```\n{"status": "completed", "value": 42}\n```',
            {"status": "completed", "value": 42},
        ),
        (
            '```JSON\r\n{"output": "final answer"}\r\n```',
            "final answer",
        ),
        (
            '```json {"output": [1, 2, 3]} ```',
            [1, 2, 3],
        ),
    ],
)
def test_planner_valid_fenced_json_completion(fenced_payload: str, expected_output: Any):
    provider = MockLLMProvider([LLMResponse(content=fenced_payload)])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Return fenced JSON", available_tools=(), history=())

    assert action.action_type == AgentActionType.FINISH
    assert action.output == expected_output


@pytest.mark.parametrize(
    "malformed_payload",
    [
        '```json\n{"output": invalid_syntax}\n```',
        '```json\n{"output": 123}',  # Unclosed markdown fence
        '```python\n{"output": "not_json_fence"}\n```',  # Non-JSON language fence
        '```json\n[1, 2, 3]\n```',  # Fenced array instead of JSON object
        'Here is the summary:\n```json\n{"output": 42}\n```',  # Mixed prose + fence
    ],
)
def test_planner_malformed_or_non_json_fence_falls_back_to_raw_text(malformed_payload: str):
    provider = MockLLMProvider([LLMResponse(content=malformed_payload)])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Fallback raw text", available_tools=(), history=())

    assert action.action_type == AgentActionType.FINISH
    assert action.output == malformed_payload.strip()


# ---------------------------------------------------------------------------
# 4. Explicit Model Failure (FAIL)
# ---------------------------------------------------------------------------


def test_planner_explicit_fail_text_prefix():
    provider = MockLLMProvider(
        [LLMResponse(content="FAIL: Could not locate data for specified user")]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Find missing user", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "FAIL: Could not locate data" in action.thought


def test_planner_explicit_fail_json():
    provider = MockLLMProvider(
        [LLMResponse(content='{"action": "fail", "reason": "Resource exhausted"}')]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Heavy task", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL


def test_planner_explicit_fail_fenced_json():
    provider = MockLLMProvider(
        [LLMResponse(content='```json\n{"action": "fail", "reason": "Quota exceeded"}\n```')]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Fenced fail task", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Quota exceeded" in action.thought


def test_planner_safety_block_maps_to_fail():
    provider = MockLLMProvider(
        [
            LLMResponse(
                content="Safety violation details",
                finish_reason=LLMFinishReason.SAFETY,
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Restricted goal", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Safety block" in action.thought


def test_planner_model_error_maps_to_fail():
    provider = MockLLMProvider(
        [
            LLMResponse(
                content="Model generation failed internally",
                finish_reason=LLMFinishReason.ERROR,
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Crash goal", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Model error" in action.thought


# ---------------------------------------------------------------------------
# 5. Tool Call Validation Rejections
# ---------------------------------------------------------------------------


def test_planner_rejects_unknown_tool(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="unknown_tool", arguments={"x": 1}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Test unknown", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Unknown tool 'unknown_tool'" in action.thought
    assert "multiply" in action.thought


def test_planner_rejects_missing_required_arguments(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    # Missing parameter 'b'
                    FunctionCall(name="multiply", arguments={"a": 10}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Multiply 10", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Missing required argument(s): ['b']" in action.thought


def test_planner_rejects_incompatible_argument_type(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    # Passed bool for int
                    FunctionCall(name="multiply", arguments={"a": True, "b": 5}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Type test", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Incompatible type for argument 'a': expected int, got bool" in action.thought


def test_planner_rejects_unexpected_arguments(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="multiply", arguments={"a": 2, "b": 3, "extra": "bogus"}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Extra test", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Unexpected argument(s): ['extra']" in action.thought


def test_planner_rejects_multiple_concurrent_function_calls(sample_tools: list[ToolSpec]):
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="multiply", arguments={"a": 1, "b": 2}),
                    FunctionCall(name="greet", arguments={"name": "Alice"}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Multi test", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Multiple concurrent function calls" in action.thought


# ---------------------------------------------------------------------------
# 6. Ambiguous and Empty Responses
# ---------------------------------------------------------------------------


def test_planner_rejects_empty_response():
    provider = MockLLMProvider([LLMResponse(content="", finish_reason=LLMFinishReason.STOP)])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Empty", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Ambiguous or empty model response" in action.thought


def test_planner_rejects_whitespace_response():
    provider = MockLLMProvider([LLMResponse(content="   \n\t  ")])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Whitespace", available_tools=(), history=())

    assert action.action_type == AgentActionType.FAIL
    assert "Ambiguous or empty model response" in action.thought


def test_planner_rejects_unparsed_tool_call_text(sample_tools: list[ToolSpec]):
    # Model hallucinated text call syntax instead of emitting a FunctionCall
    provider = MockLLMProvider([LLMResponse(content="I will execute multiply(a=5, b=6) now.")])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Compute", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "model text appears to invoke tool" in action.thought


@pytest.mark.parametrize(
    "malformed_call_text",
    [
        "multiply(a=5, b=6)",
        "`greet(name='Alice')`",
        "```python\nmultiply(a=5, b=6)\n```",
        "Action: multiply(a=5, b=6)",
        "Tool call: greet(name='Alice')",
        "Let me call greet(name='Alice').",
        "Calling multiply(a=5, b=6)...",
        "Please execute multiply(a=5, b=6).",
        "multiply(a=5, b=",
        "Action: greet(name=",
    ],
)
def test_planner_rejects_genuinely_malformed_tool_call_responses(
    sample_tools: list[ToolSpec], malformed_call_text: str
):
    provider = MockLLMProvider([LLMResponse(content=malformed_call_text)])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Invoke tool", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FAIL
    assert "model text appears to invoke tool" in action.thought


@pytest.mark.parametrize(
    "prose_response",
    [
        "I called multiply(4, 5) and the final answer is 20.",
        "I used multiply(4, 5) to calculate 20.",
        "The greet(name='Alice') tool returned Hello, Friend Alice!.",
        "Calling multiply(4, 5) returned 20.",
        "After calling multiply(4, 5), the result is 20.",
        "Using the multiply (integer multiplication) tool, the answer is 20.",
        "No need to call greet(); the answer is Hello!",
        "Result: multiply(4, 5) = 20",
    ],
)
def test_planner_allows_ordinary_prose_mentioning_tool_calls(
    sample_tools: list[ToolSpec], prose_response: str
):
    provider = MockLLMProvider([LLMResponse(content=prose_response)])
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Explain result", available_tools=sample_tools, history=())

    assert action.action_type == AgentActionType.FINISH
    assert action.output == prose_response


# ---------------------------------------------------------------------------
# 7. Provider Exceptions
# ---------------------------------------------------------------------------


def test_planner_propagates_timeout_error():
    provider = MockLLMProvider([LLMTimeoutError("Request timed out after 5.0s", timeout_seconds=5.0)])
    planner = LLMPlanner(provider=provider)

    with pytest.raises(LLMTimeoutError, match="Request timed out"):
        planner.plan(goal="Timeout test", available_tools=(), history=())


def test_planner_propagates_provider_error():
    provider = MockLLMProvider([LLMProviderError("Internal Server Error", status_code=500)])
    planner = LLMPlanner(provider=provider)

    with pytest.raises(LLMProviderError, match="Internal Server Error"):
        planner.plan(goal="Error test", available_tools=(), history=())


def test_planner_propagates_auth_error():
    provider = MockLLMProvider([LLMAuthenticationError("Invalid API key")])
    planner = LLMPlanner(provider=provider)

    with pytest.raises(LLMAuthenticationError, match="Invalid API key"):
        planner.plan(goal="Auth test", available_tools=(), history=())


def test_planner_raises_format_error_on_non_response_object():
    class BadProvider:
        @property
        def provider_name(self):
            return "bad"

        @property
        def model_name(self):
            return "bad-model"

        def generate(self, *args, **kwargs):
            return "not an LLMResponse"  # Invalid!

    planner = LLMPlanner(provider=BadProvider())  # type: ignore[arg-type]

    with pytest.raises(LLMResponseFormatError, match="Provider returned invalid response type"):
        planner.plan(goal="Bad response test", available_tools=(), history=())


# ---------------------------------------------------------------------------
# 8. Bounded History Handling
# ---------------------------------------------------------------------------


def test_planner_history_bounded():
    provider = MockLLMProvider([LLMResponse(content="Final step")])
    planner = LLMPlanner(provider=provider, max_history_steps=2)

    # Construct 4 prior steps
    steps = [
        AgentStep(
            step_number=1,
            action=AgentAction(
                action_type=AgentActionType.TOOL_CALL,
                tool_name="tool_1",
                arguments={"step": 1},
            ),
            tool_result=ToolExecutionResult(
                tool_name="tool_1",
                status=ToolExecutionStatus.SUCCESS,
                output="res_1",
                is_success=True,
            ),
        ),
        AgentStep(
            step_number=2,
            action=AgentAction(
                action_type=AgentActionType.TOOL_CALL,
                tool_name="tool_2",
                arguments={"step": 2},
            ),
            tool_result=ToolExecutionResult(
                tool_name="tool_2",
                status=ToolExecutionStatus.SUCCESS,
                output="res_2",
                is_success=True,
            ),
        ),
        AgentStep(
            step_number=3,
            action=AgentAction(
                action_type=AgentActionType.TOOL_CALL,
                tool_name="tool_3",
                arguments={"step": 3},
            ),
            tool_result=ToolExecutionResult(
                tool_name="tool_3",
                status=ToolExecutionStatus.SUCCESS,
                output="res_3",
                is_success=True,
            ),
        ),
        AgentStep(
            step_number=4,
            action=AgentAction(
                action_type=AgentActionType.TOOL_CALL,
                tool_name="tool_4",
                arguments={"step": 4},
            ),
            tool_result=ToolExecutionResult(
                tool_name="tool_4",
                status=ToolExecutionStatus.SUCCESS,
                output="res_4",
                is_success=True,
            ),
        ),
    ]

    action = planner.plan(goal="Test history truncation", available_tools=(), history=steps)
    assert action.action_type == AgentActionType.FINISH

    # Verify recorded messages
    call = provider.recorded_calls[0]
    messages = call["messages"]

    # 1. Goal is preserved at index 0
    assert messages[0].content == "Goal: Test history truncation"
    # 2. Omitted step notice is present
    assert "2 earlier deliberation step(s) omitted" in messages[1].content
    # 3. Only the last 2 steps (steps 3 and 4) are present in the tail
    tool_names = [
        m.function_calls[0].name
        for m in messages
        if m.role == LLMRole.MODEL and m.function_calls
    ]
    assert tool_names == ["tool_3", "tool_4"]
    # 4. Latest tool result (res_4) is preserved
    tool_contents = [m.content for m in messages if m.role == LLMRole.TOOL]
    assert any("res_4" in str(c) for c in tool_contents)


def test_planner_truncates_oversized_tool_output():
    provider = MockLLMProvider([LLMResponse(content="Done")])
    planner = LLMPlanner(provider=provider, max_tool_output_chars=120)

    huge_output = "X" * 1000
    step = AgentStep(
        step_number=1,
        action=AgentAction(action_type=AgentActionType.TOOL_CALL, tool_name="fetch"),
        tool_result=ToolExecutionResult(
            tool_name="fetch",
            status=ToolExecutionStatus.SUCCESS,
            output=huge_output,
            is_success=True,
        ),
    )

    planner.plan(goal="Huge output test", available_tools=(), history=(step,))

    call = provider.recorded_calls[0]
    tool_msg = [m for m in call["messages"] if m.role == LLMRole.TOOL][0]
    assert "truncated" in tool_msg.content
    assert len(tool_msg.content) < 500


# ---------------------------------------------------------------------------
# 9. Credential Sanitization
# ---------------------------------------------------------------------------


def test_planner_sanitizes_credentials_in_thought():
    provider = MockLLMProvider(
        [
            LLMResponse(
                content="Result",
                thought="Using key api_key=AIzaSySecretKey12345678901234567890123",
            )
        ]
    )
    planner = LLMPlanner(provider=provider)

    action = planner.plan(goal="Secret test", available_tools=(), history=())

    assert "AIzaSy" not in action.thought
    assert "[REDACTED]" in action.thought


# ---------------------------------------------------------------------------
# 10. End-to-End Agent Integration
# ---------------------------------------------------------------------------


def test_agent_integration_multi_step_flow(sample_tools: list[ToolSpec]):
    registry = ToolRegistry()
    for t in sample_tools:
        registry.register(t)
    fast_orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=fast_orchestrator)

    # 2-step mock response: tool call, then finish with tool's output
    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="multiply", arguments={"a": 4, "b": 5}),
                ),
                thought="Step 1: multiply 4 * 5",
            ),
            LLMResponse(
                content="20",
                thought="Step 2: result is 20",
            ),
        ]
    )
    planner = LLMPlanner(provider=provider)
    agent = Agent(bridge=bridge, planner=planner, max_steps=5, max_tool_calls=5)

    result = agent.run(goal="Multiply 4 and 5")

    assert result.status == AgentStatus.COMPLETED
    assert result.is_success is True
    assert result.output == "20"
    assert result.total_steps == 2
    assert result.total_tool_calls == 1
    assert result.steps[0].tool_result is not None
    assert result.steps[0].tool_result.output == 20


def test_agent_integration_provider_timeout_contained():
    registry = ToolRegistry()
    fast_orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=fast_orchestrator)

    provider = MockLLMProvider([LLMTimeoutError("Socket timeout", timeout_seconds=2.0)])
    planner = LLMPlanner(provider=provider)
    agent = Agent(bridge=bridge, planner=planner)

    result = agent.run(goal="Timeout test")

    assert result.status == AgentStatus.PLANNING_ERROR
    assert result.is_success is False
    assert "LLMTimeoutError" in result.error
    assert "Socket timeout" in result.error


def test_agent_integration_unknown_tool_rejection(sample_tools: list[ToolSpec]):
    registry = ToolRegistry()
    for t in sample_tools:
        registry.register(t)
    fast_orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=fast_orchestrator)

    provider = MockLLMProvider(
        [
            LLMResponse(
                function_calls=(
                    FunctionCall(name="non_existent_tool", arguments={}),
                )
            )
        ]
    )
    planner = LLMPlanner(provider=provider)
    agent = Agent(bridge=bridge, planner=planner)

    result = agent.run(goal="Unknown tool test")

    assert result.status == AgentStatus.FAILED
    assert result.is_success is False
    assert "Unknown tool 'non_existent_tool'" in result.error
    assert result.total_tool_calls == 0  # No tool was called!
