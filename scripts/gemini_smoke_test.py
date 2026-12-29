"""Controlled live smoke-test utility for Google Gemini integration in SHAR.

This script provides two controlled verification workflows:
1. 'text': Makes one low-token text generation request to verify connectivity and authentication.
2. 'tool': Runs a bounded deliberation test with a harmless in-memory demo tool through
   Agent, LLMPlanner, and ToolOrchestratorBridge.

SAFETY GUARANTEES:
- Reads GEMINI_API_KEY strictly from the environment; never hard-codes credentials.
- Never prints or logs API keys, authorization headers, or sensitive payloads.
- Applies strict step bounds (max_steps=3, max_tool_calls=2) and harmless in-memory tools.
- Does not run automatically during pytest or runtime initialization.

Usage:
    python scripts/gemini_smoke_test.py text [--model MODEL]
    python scripts/gemini_smoke_test.py tool [--model MODEL]
    python scripts/gemini_smoke_test.py all [--model MODEL]
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable, Optional

from shar.agent import Agent, AgentStatus
from shar.llm import (
    DEFAULT_GEMINI_MODEL,
    GeminiProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMMessage,
    LLMPlanner,
    LLMProvider,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseFormatError,
    LLMRole,
    LLMTimeoutError,
    sanitize_credentials,
)
from shar.orchestrator import RecoveryOrchestrator
from shar.tools import (
    ToolOrchestratorBridge,
    ToolParameter,
    ToolRegistry,
    ToolSpec,
)

DEFAULT_SMOKE_TIMEOUT_SECONDS: float = 30.0


def _check_credentials(print_fn: Callable[[str], None]) -> bool:
    """Verifies that GEMINI_API_KEY is present in the environment."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        print_fn("Status: FAILED [MissingCredentials]")
        print_fn("Error: GEMINI_API_KEY environment variable is not set or empty.")
        print_fn("Guidance: Set the environment variable in your terminal session before running:")
        print_fn("  PowerShell (Windows): $env:GEMINI_API_KEY = \"your-api-key\"")
        print_fn("  CMD (Windows):        set GEMINI_API_KEY=your-api-key")
        print_fn("  Bash/zsh (Linux/Mac): export GEMINI_API_KEY=\"your-api-key\"")
        return False
    return True


def resolve_model(cli_model: Optional[str] = None) -> str:
    """Resolves the target Gemini model name using strict configuration precedence:

    1. Explicit CLI argument / function parameter (if provided and non-empty)
    2. GEMINI_MODEL environment variable (if set and non-empty)
    3. DEFAULT_GEMINI_MODEL fallback ("gemini-3.8-flash")

    Args:
        cli_model: Optional explicit model name override.

    Returns:
        Resolved model name string.
    """
    if cli_model is not None and cli_model.strip():
        return cli_model.strip()
    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    if env_model:
        return env_model
    return DEFAULT_GEMINI_MODEL


def run_text_smoke_test(
    provider: Optional[LLMProvider] = None,
    print_fn: Callable[[str], None] = print,
    model: Optional[str] = None,
) -> bool:
    """Executes a single low-token text generation request to verify API connectivity.

    Args:
        provider: Optional pre-configured LLMProvider (useful for testing with mock transport).
        print_fn: Callable used for output (defaults to print).
        model: Optional model name. If provider is omitted, resolves model using
            precedence: model argument > GEMINI_MODEL env var > DEFAULT_GEMINI_MODEL.

    Returns:
        True if the request succeeded; False otherwise.
    """
    if provider is None and not _check_credentials(print_fn):
        return False

    try:
        resolved_model = resolve_model(model)
        active_provider = provider or GeminiProvider(model=resolved_model)
        target_model = getattr(active_provider, "model_name", resolved_model)

        print_fn("=" * 65)
        print_fn("SHAR GEMINI SMOKE TEST: Text Generation")
        print_fn(f"Target Model: {target_model}")
        print_fn("=" * 65)

        prompt_msg = LLMMessage(
            role=LLMRole.USER,
            content="Reply with exactly the single word: PONG",
        )

        print_fn(f"Dispatching request (timeout={int(DEFAULT_SMOKE_TIMEOUT_SECONDS)}s)...")
        response = active_provider.generate(
            messages=[prompt_msg],
            timeout_seconds=DEFAULT_SMOKE_TIMEOUT_SECONDS,
        )

        clean_text = sanitize_credentials(response.content or "").strip()
        print_fn("Status: SUCCESS")
        print_fn(f"Model Response: {clean_text!r}")
        print_fn(f"Finish Reason:  {response.finish_reason.value}")
        if response.usage:
            print_fn(
                f"Token Usage:    prompt={response.usage.prompt_tokens}, "
                f"completion={response.usage.completion_tokens}, "
                f"total={response.usage.total_tokens}"
            )
        return True

    except LLMAuthenticationError as exc:
        print_fn("Status: FAILED [AuthenticationError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        print_fn("Check that your GEMINI_API_KEY is valid and authorized for the Gemini API.")
        return False
    except LLMRateLimitError as exc:
        print_fn("Status: FAILED [RateLimitError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        if exc.retry_after_seconds:
            print_fn(f"Retry After: {exc.retry_after_seconds} seconds")
        return False
    except LLMTimeoutError as exc:
        print_fn("Status: FAILED [TimeoutError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMConfigurationError as exc:
        print_fn("Status: FAILED [ConfigurationError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMResponseFormatError as exc:
        print_fn("Status: FAILED [ResponseFormatError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMProviderError as exc:
        print_fn("Status: FAILED [ProviderError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        if exc.status_code:
            print_fn(f"HTTP Status: {exc.status_code}")
        return False
    except LLMError as exc:
        print_fn("Status: FAILED [LLMError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except Exception as exc:
        print_fn("Status: FAILED [UnexpectedException]")
        print_fn(f"Error: {type(exc).__name__}: {sanitize_credentials(str(exc))}")
        return False


def run_tool_smoke_test(
    provider: Optional[LLMProvider] = None,
    print_fn: Callable[[str], None] = print,
    model: Optional[str] = None,
) -> bool:
    """Executes a bounded deliberation test with a harmless local demo tool.

    Workflow:
    - Registers a harmless in-memory 'add_integers' tool (no filesystem or shell access).
    - Requires 'math_operations' permission, supplied by trusted host context.
    - Limits execution strictly to max_steps=3 and max_tool_calls=2.
    - Uses Agent + LLMPlanner + ToolOrchestratorBridge.

    Args:
        provider: Optional pre-configured LLMProvider (useful for testing with mock transport).
        print_fn: Callable used for output (defaults to print).
        model: Optional model name. If provider is omitted, resolves model using
            precedence: model argument > GEMINI_MODEL env var > DEFAULT_GEMINI_MODEL.

    Returns:
        True if the goal completed successfully; False otherwise.
    """
    if provider is None and not _check_credentials(print_fn):
        return False

    # 1. Register harmless in-memory demo tool
    def add_integers(a: int, b: int) -> int:
        return a + b

    tool = ToolSpec(
        name="add_integers",
        description="Calculates the sum of two integers a and b",
        callable=add_integers,
        parameters=(
            ToolParameter(name="a", type=int, description="First integer"),
            ToolParameter(name="b", type=int, description="Second integer"),
        ),
        required_permissions=frozenset({"math_operations"}),
        is_idempotent=True,
    )

    registry = ToolRegistry()
    registry.register(tool)
    orchestrator = RecoveryOrchestrator(sleep_fn=lambda _: None)
    bridge = ToolOrchestratorBridge(registry=registry, orchestrator=orchestrator)

    try:
        resolved_model = resolve_model(model)
        active_provider = provider or GeminiProvider(model=resolved_model)
        target_model = getattr(active_provider, "model_name", resolved_model)

        print_fn("=" * 65)
        print_fn("SHAR GEMINI SMOKE TEST: Controlled Tool Calling")
        print_fn(f"Target Model: {target_model}")
        print_fn("Boundaries:   max_steps=3, max_tool_calls=2")
        print_fn("=" * 65)

        planner = LLMPlanner(
            provider=active_provider,
            max_history_steps=3,
            timeout_seconds=DEFAULT_SMOKE_TIMEOUT_SECONDS,
        )
        agent = Agent(
            bridge=bridge,
            planner=planner,
            max_steps=3,
            max_tool_calls=2,
            goal_verifier=lambda out: "42" in str(out) or out == 42,
        )

        goal = "Compute 18 + 24 using the add_integers tool and provide the final sum."
        perms = frozenset({"math_operations"})

        print_fn("Starting bounded agent deliberation...")
        result = agent.run(goal=goal, caller_permissions=perms)

        if result.is_success:
            print_fn("Status: SUCCESS")
            print_fn(f"Agent Status:        {result.status.value} (verified={result.is_verified})")
            print_fn(f"Final Output:        {sanitize_credentials(str(result.output))}")
            print_fn(f"Deliberation Steps:  {result.total_steps}")
            print_fn(f"Tool Calls Executed: {result.total_tool_calls}")
            print_fn(f"Elapsed Time:        {result.total_elapsed_ms:.1f} ms")
            return True
        else:
            print_fn("Status: FAILED")
            print_fn(f"Agent Status: {result.status.value}")
            print_fn(f"Error Detail: {sanitize_credentials(str(result.error))}")
            print_fn(f"Deliberation Steps: {result.total_steps}")
            return False

    except LLMAuthenticationError as exc:
        print_fn("Status: FAILED [AuthenticationError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMRateLimitError as exc:
        print_fn("Status: FAILED [RateLimitError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMTimeoutError as exc:
        print_fn("Status: FAILED [TimeoutError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except LLMError as exc:
        print_fn("Status: FAILED [LLMError]")
        print_fn(f"Error: {sanitize_credentials(str(exc))}")
        return False
    except Exception as exc:
        print_fn("Status: FAILED [UnexpectedException]")
        print_fn(f"Error: {type(exc).__name__}: {sanitize_credentials(str(exc))}")
        return False


def main(
    argv: Optional[list[str]] = None,
    provider: Optional[LLMProvider] = None,
    print_fn: Callable[[str], None] = print,
) -> int:
    """CLI entry point for manual smoke testing."""
    raw_args = list(argv if argv is not None else sys.argv[1:])

    cli_model: Optional[str] = None
    target: Optional[str] = None

    idx = 0
    while idx < len(raw_args):
        arg = raw_args[idx]
        if arg == "--model":
            if (
                idx + 1 >= len(raw_args)
                or raw_args[idx + 1].startswith("-")
                or not raw_args[idx + 1].strip()
            ):
                print_fn("Error: --model requires a model name argument.")
                return 1
            cli_model = raw_args[idx + 1].strip()
            idx += 2
        elif arg.startswith("--model="):
            val = arg.split("=", 1)[1].strip()
            if not val:
                print_fn("Error: --model requires a model name argument.")
                return 1
            cli_model = val
            idx += 1
        elif arg in ("-h", "--help", "help"):
            target = "help"
            idx += 1
        elif not arg.startswith("-") or arg in ("--text", "--tool", "--all"):
            if target is None:
                target = arg.lower()
            idx += 1
        else:
            print_fn(f"Error: Unrecognized option '{arg}'.")
            return 1

    if target is None or target == "help":
        print_fn("SHAR Gemini Smoke Test Utility")
        print_fn()
        print_fn("Usage:")
        print_fn("  python scripts/gemini_smoke_test.py text [--model MODEL]    # Verify connectivity & authentication")
        print_fn("  python scripts/gemini_smoke_test.py tool [--model MODEL]    # Bounded tool calling with Agent & Bridge")
        print_fn("  python scripts/gemini_smoke_test.py all [--model MODEL]     # Run both smoke tests in sequence")
        print_fn()
        print_fn("Options:")
        print_fn("  --model MODEL   Target Gemini model name (overrides GEMINI_MODEL env var and default)")
        print_fn()
        print_fn("Requirements:")
        print_fn("  Ensure GEMINI_API_KEY environment variable is set prior to invocation.")
        print_fn("  Optionally set GEMINI_MODEL to specify a default model.")
        return 0

    if target in ("text", "--text"):
        success = run_text_smoke_test(provider=provider, print_fn=print_fn, model=cli_model)
        return 0 if success else 1
    elif target in ("tool", "--tool", "tools"):
        success = run_tool_smoke_test(provider=provider, print_fn=print_fn, model=cli_model)
        return 0 if success else 1
    elif target in ("all", "--all"):
        text_ok = run_text_smoke_test(provider=provider, print_fn=print_fn, model=cli_model)
        print_fn("")
        tool_ok = run_tool_smoke_test(provider=provider, print_fn=print_fn, model=cli_model)
        return 0 if (text_ok and tool_ok) else 1
    else:
        print_fn(f"Error: Unknown target '{target}'. Use 'text', 'tool', or 'all'.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
