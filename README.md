# Self-Healing Agent Runtime (SHAR)

A lightweight, deterministic Python runtime providing resilient task execution, automated failure classification, self-healing recovery orchestration, post-execution output verification, permission-controlled tool execution, bounded agent coordination, and provider-independent LLM planning.

SHAR is built with **zero third-party runtime dependencies**, relying strictly on the Python Standard Library (including standard `urllib.request` for LLM HTTP communication) to ensure deterministic execution, inspectable safety boundaries, and high testability.

---

## Problem Statement & Motivation

Many modern AI agent platforms couple LLM deliberation directly to unconstrained tool execution, lack semantic post-execution verification, suffer from uncontained recovery loops, or depend on heavy third-party framework abstraction layers.

SHAR addresses these challenges through a modular, defense-in-depth architecture:
1. **Safety & Permission Isolation**: Tools are governed by strict caller-permission sets evaluated both prior to prompt synthesis and immediately before execution at the bridge boundary.
2. **Deterministic Self-Healing**: Failures are classified into transient, permanent, or unknown categories. Retries, backoff schedules, and fallbacks are evaluated against explicit idempotency, timeout-safety, and cumulative budget gates.
3. **Decoupled Output Verification**: Raw task completion is decoupled from semantic output correctness.
4. **Provider-Agnostic LLM Deliberation**: An autonomous `LLMPlanner` operates against a generic `LLMProvider` protocol, containing model deliberation within strict step limits, tool-call caps, and credential-sanitizing exception boundaries.
5. **Zero External Runtime Footprint**: The entire runtime runs on standard Python 3.11+, making it completely transparent, reproducible, and easily defensible in technical architecture interviews.

---

## Architecture Overview

SHAR implements a multi-layer pipeline architecture where each component has distinct, isolated responsibilities:

```
[ User Goal / Host Application ]
               │
               ▼
   [ Agent Coordination Layer ]  ◄── (Agent, AgentPlanner: ScriptedPlanner or LLMPlanner)
               │
               ├──────────────────────────┐
               ▼                          ▼
    [ LLM Provider Layer ]     [ Tool Integration Layer ]
    (GeminiProvider,           (ToolOrchestratorBridge,
     LLMProvider protocol,      ToolRegistry, ToolSpec,
     models: FunctionCall,      ToolParameter)
     LLMMessage, LLMResponse)             │
                                          ▼
                               [ Recovery Orchestration ]
                               (RecoveryOrchestrator, RecoveryPolicy,
                                RecoveryMemory, TaskRunner, OutputVerifier)
```

### Component Responsibilities

1. **Task Execution (`Task`, `TaskRunner`)**:
   * Encapsulates units of work with arguments, execution-time validators, deadlines (`timeout_seconds`), and idempotency declarations.
   * Dispatches timed tasks to an internal `ThreadPoolExecutor`.
   * **Safety Boundary**: Accurately accounts for the fact that CPython worker threads cannot be forcibly killed externally upon timeout.
2. **Failure Detection & Diagnosis (`FailureDetector`, `DiagnosisEngine`)**:
   * Deterministically classifies execution failures into `TRANSIENT`, `PERMANENT`, or `UNKNOWN` based on exception registries.
   * Diagnoses structured root causes without external LLM or network dependencies.
3. **Recovery Policy (`RecoveryPolicy`)**:
   * Pure decision engine evaluating 5 safety gates: failure category, idempotency confirmation, timeout retry authorization, retry caps, and cumulative recovery budgets.
   * Authorizes exponential backoff delays with optional bounded jitter.
   * Refuses retries or fallback transitions on timed-out tasks unless `safe_to_retry_on_timeout` was explicitly declared.
4. **Recovery Orchestrator (`RecoveryOrchestrator`)**:
   * Loop controller coordinating execution attempts, backoff sleeps, bounded fallback delegation (`max_fallback_depth`), and attempt history tracking.
   * Enforces wall-clock recovery budgets across all attempts and fallback tasks.
5. **Output Verification & Memory (`OutputVerifier`, `RecoveryMemory`)**:
   * Decouples raw execution success from semantic output correctness. Enforces strict boolean verification invariants.
   * Maintains a bounded, thread-safe FIFO memory capturing anonymized recovery metadata for statistical observation without influencing policy decisions.
6. **Tool Integration (`ToolRegistry`, `ToolOrchestratorBridge`)**:
   * Defines typed parameters (`ToolParameter`) with strict validation (including a guard preventing `bool` from passing as `int`).
   * Enforces caller permissions immediately before execution at the bridge boundary.
   * Validates fallback tool permissions independently to prevent privilege escalation.
7. **Agent Coordination (`Agent`, `ScriptedPlanner`)**:
   * Coordinates multi-step goal execution through the tool bridge.
   * Enforces strict step limits (`max_steps`) and tool-call caps (`max_tool_calls`) prior to invocation.
   * Keeps tool-level verification distinct from overall goal-level verification.
8. **LLM Deliberation & Provider Layer (`LLMPlanner`, `GeminiProvider`, `LLMProvider`)**:
   * `LLMProvider` protocol defines an abstract interface for text generation and structured tool calling.
   * `LLMPlanner` formats goal and step history into bounded conversation turns, validates candidate tool calls against available `ToolSpec` definitions, and translates model outcomes into immutable `AgentAction` decisions.
   * `GeminiProvider` provides a zero-dependency standard-library (`urllib.request`) adapter for the Google Gemini REST API.
   * Preserves provider continuation tokens (`thoughtSignature` / `thought_signature`) required by Gemini 3 thinking models across multi-turn function calls.
   * Enforces header-based authentication (`x-goog-api-key`), credential sanitization, timeout controls, and 10MB response-size caps.

---

## Current Status & Implemented Phases

* **Phase 1**: Core runtime foundation (`Task`, `TaskRunner`, structured JSON logging).
* **Phase 2**: Failure detection and diagnosis engine.
* **Phase 3**: Recovery policy engine and recovery orchestration.
* **Phase 4**: Output verification and observational recovery memory.
* **Phase 5**: Deterministic evaluation suite and 3-baseline benchmark harness.
* **Phase 6**: Permission-aware tool integration (`ToolSpec`, `ToolRegistry`, `ToolOrchestratorBridge`) and bounded agent coordination (`Agent`, `ScriptedPlanner`, `AgentResult`).
* **Phase 7**: Provider-independent LLM contracts and models (`LLMMessage`, `LLMResponse`, `FunctionCall`), bounded `LLMPlanner`, standard-library `GeminiProvider`, cryptographic `thought_signature` preservation, offline test suite expansion, and controlled Gemini smoke tests.

### Design Boundary Clarifications
* **Dual Planning Modes**: SHAR supports both deterministic scripted execution (`ScriptedPlanner`) for predictable testing and autonomous model-based deliberation (`LLMPlanner`) for dynamic goals.
* **Tool-Level vs. Goal-Level Verification**: Goal verification (`goal_verifier` on `Agent`) validates final task success independently of individual tool execution. While tools *can* declare a verifier on their `ToolSpec`, not every tool requires or declares one.
* **Benchmark Scope**: Benchmark results reflect deterministic project test workloads and do not constitute independent real-world operational guarantees.
* **Educational & Portfolio Scope**: Built as a demonstrative runtime for systems/agent architecture interviews; not intended as a multi-tenant production cloud platform.

---

## Project Structure

```text
self-healing-agent-runtime/
├── benchmarks/
│   ├── results/                  # Generated benchmark output (git-ignored)
│   └── run_benchmark.py          # Standalone 11-workload benchmark harness
├── scripts/
│   └── gemini_smoke_test.py      # Controlled live smoke-test utility (text & tool modes)
├── src/
│   ├── main.py                   # Sample application entry point
│   └── shar/                     # Core runtime package
│       ├── __init__.py           # Public API exports
│       ├── agent.py              # Agent coordinator and ScriptedPlanner
│       ├── detector.py           # Failure classification
│       ├── diagnosis.py          # Root cause analysis
│       ├── logger.py             # Structured JSON logger
│       ├── memory.py             # Observational recovery memory
│       ├── models.py             # Core dataclasses and enums
│       ├── orchestrator.py       # RecoveryOrchestrator loop
│       ├── policy.py             # Gated recovery decision engine
│       ├── runner.py             # TaskRunner and thread pool management
│       ├── tools.py              # ToolParameter, ToolSpec, ToolOrchestratorBridge
│       ├── verifier.py           # OutputVerifier
│       └── llm/                  # Phase 7 LLM integration package
│           ├── __init__.py       # LLM module public exports
│           ├── gemini.py         # Standard-library Gemini REST API adapter
│           ├── models.py         # Normalized LLM data models & exception hierarchy
│           ├── planner.py        # Generic LLMPlanner implementing AgentPlanner
│           └── provider.py       # LLMProvider protocol specification
├── tests/                        # Comprehensive test suite (403 offline tests)
│   ├── test_agent.py             # Agent deliberation and ScriptedPlanner tests
│   ├── test_benchmark_metrics.py # Benchmark metrics validation
│   ├── test_detector.py          # Failure classification tests
│   ├── test_diagnosis.py         # Root-cause analysis tests
│   ├── test_evaluation_scenarios.py # 18 end-to-end evaluation scenarios
│   ├── test_gemini_provider.py   # GeminiProvider offline tests with mock transport
│   ├── test_llm_models.py        # LLM data models and credential sanitization tests
│   ├── test_llm_planner.py       # LLMPlanner bounded history and validation tests
│   ├── test_memory.py            # Observational recovery memory tests
│   ├── test_orchestrator.py      # Recovery orchestrator loop and policy tests
│   ├── test_policy.py            # Recovery policy safety gate tests
│   ├── test_recovery_models.py   # Core dataclasses and invariant tests
│   ├── test_runner.py            # TaskRunner thread pool execution tests
│   ├── test_smoke_test.py        # Deterministic smoke test harness tests
│   ├── test_tools.py             # ToolSpec, ToolRegistry, and Bridge permission tests
│   └── test_verifier.py          # OutputVerifier tests
├── .gitignore
├── pyproject.toml                # Project metadata and pytest configuration
└── README.md
```

---

## Prerequisites & Setup

### Prerequisites
* Python `>= 3.11` (Tested on Python 3.14.3 on Windows).
* Virtual environment (`venv`).

### Setup
Clone the repository and set up a virtual environment:

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Activate virtual environment (Linux/macOS)
source .venv/bin/activate

# Install development dependencies (pytest)
pip install pytest>=8.0
```

---

## Running Offline Tests & Benchmarks

All unit, scenario, and integration tests run **100% offline** without network requests, API keys, or external service dependencies. Mock transports and synthetic providers are used to test error handling, timeouts, safety filters, and response serialization deterministically.

### 1. Run the Pytest Suite
Execute all 403 offline tests (latest verified result: **403 passed**):

```powershell
# Run complete test suite quietly
.venv\Scripts\pytest -q

# Run specific LLM, agent, and tool test suites with verbose output
.venv\Scripts\pytest tests/test_llm_models.py tests/test_llm_planner.py tests/test_gemini_provider.py tests/test_agent.py -v
```

### 2. Run the Benchmark Harness
SHAR includes a deterministic benchmark evaluating 11 representative workloads across three distinct operational baselines:
* **Baseline A (Unassisted)**: Single-attempt execution via `TaskRunner` with recovery disabled.
* **Baseline B (Self-Healing)**: Full recovery orchestration (retries, backoff, fallbacks, verifiers) with memory disabled.
* **Baseline C (SHAR + Memory)**: Full recovery orchestration with observational `RecoveryMemory` enabled.

```powershell
.venv\Scripts\python benchmarks/run_benchmark.py
```

*Note: Under identical workloads, Baselines B and C produce 100% identical execution and verification verdicts, demonstrating that `RecoveryMemory` is purely observational and does not alter policy decisions.*

---

## Live Gemini Smoke Testing

SHAR includes an optional manual smoke test script ([`scripts/gemini_smoke_test.py`](scripts/gemini_smoke_test.py)) to verify live connectivity and multi-turn tool calling with the Google Gemini API.

> [!IMPORTANT]
> The smoke test requires a valid Google Gemini API key. Offline unit and scenario tests do **not** require an API key and never make network calls.

### 1. Configure the API Key Safely
Set the `GEMINI_API_KEY` environment variable in your terminal session before running live tests. Never hard-code credentials in files or commit them to source control.

```powershell
# Windows PowerShell
$env:GEMINI_API_KEY = "your-api-key-here"

# Windows Command Prompt (CMD)
set GEMINI_API_KEY=your-api-key-here

# Linux / macOS (bash / zsh)
export GEMINI_API_KEY="your-api-key-here"
```

### 2. Model Selection (Optional)
The smoke test targets `gemini-3.8-flash` by default. You can override the target model using either:
* The `--model <name>` CLI argument (highest precedence).
* The `GEMINI_MODEL` environment variable.

Configuration precedence: `--model` CLI argument > `GEMINI_MODEL` environment variable > `gemini-3.8-flash` default.

```powershell
# Optional: set default model via environment variable
$env:GEMINI_MODEL = "gemini-3.6-flash"

# Or pass explicitly via CLI
.venv\Scripts\python scripts/gemini_smoke_test.py text --model gemini-3.6-flash
```

### 3. Run Single-Turn Text Smoke Test
Sends a single low-token generation request (`"Reply with exactly the single word: PONG"`) to verify network connectivity, authentication, and token reporting:

```powershell
.venv\Scripts\python scripts/gemini_smoke_test.py text
# Or with explicit model override:
.venv\Scripts\python scripts/gemini_smoke_test.py text --model gemini-3.6-flash
```

### 4. Run Controlled Multi-Turn Tool Calling Smoke Test
Executes a bounded deliberation loop where Gemini invokes a harmless in-memory demo tool (`add_integers(a=18, b=24)`):
* The tool requires the trusted `math_operations` permission.
* Execution is bounded by `max_steps=3` and `max_tool_calls=2`.
* Tests Turn 1 function call extraction, Turn 1 local execution, Turn 2 deliberation with preserved cryptographic `thoughtSignature`, and final goal verification.

```powershell
.venv\Scripts\python scripts/gemini_smoke_test.py tool
# Or with explicit model override:
.venv\Scripts\python scripts/gemini_smoke_test.py tool --model gemini-3.6-flash
```

**Verified Live Result (Gemini 3.6 Flash)**:
* `add_integers(18, 24)` returned `42`.
* Follow-up Gemini request succeeded with `thought_signature` context intact.
* Agent status concluded as `completed (verified=True)` with 1 tool call executed in 2 deliberation steps.

---

## Usage Examples

### 1. Basic Task Execution with Self-Healing Recovery

```python
from shar import RecoveryOrchestrator, Task

attempts = 0

def flaky_network_call(endpoint: str) -> dict:
    global attempts
    attempts += 1
    if attempts < 2:
        raise ConnectionError("Temporary upstream reset")
    return {"status": "ok", "endpoint": endpoint}

# Configure an idempotent task with retry and verification boundaries
task = Task(
    name="fetch_user_data",
    callable=flaky_network_call,
    kwargs={"endpoint": "/api/v1/users"},
    is_idempotent=True,
    max_retries=2,
    backoff_base_delay=0.01,
    verifier=lambda out: isinstance(out, dict) and out.get("status") == "ok",
)

with RecoveryOrchestrator() as orchestrator:
    result = orchestrator.execute(task)

print(f"Status: {result.status.value}")           # recovered_via_retry
print(f"Total attempts: {result.total_attempts}") # 2
print(f"Verified: {result.is_verified}")           # True
print(f"Output: {result.final_result.output}")     # {'status': 'ok', 'endpoint': '/api/v1/users'}
```

### 2. Multi-Step Workflow with ScriptedPlanner

```python
from shar import (
    Agent,
    AgentAction,
    AgentActionType,
    ScriptedPlanner,
    ToolOrchestratorBridge,
    ToolParameter,
    ToolRegistry,
    ToolSpec,
)

# 1. Register tools
registry = ToolRegistry()
registry.register(ToolSpec(
    name="get_reading",
    description="Fetches raw sensor reading",
    callable=lambda sensor_id: 45.0,
    parameters=(ToolParameter(name="sensor_id", type=str),),
    is_idempotent=True,
))
registry.register(ToolSpec(
    name="calibrate",
    description="Calibrates reading with verified multiplier",
    callable=lambda raw_val, offset: (raw_val + offset) * 1.1,
    parameters=(
        ToolParameter(name="raw_val", type=float),
        ToolParameter(name="offset", type=float),
    ),
    is_idempotent=True,
    verifier=lambda out: isinstance(out, float) and out > 0.0,
))

# 2. Define deterministic planning sequence
def plan_chain(goal, tools, history):
    if len(history) == 0:
        return AgentAction(AgentActionType.TOOL_CALL, tool_name="get_reading", arguments={"sensor_id": "sensor_A"})
    if len(history) == 1:
        raw = history[0].tool_result.output
        return AgentAction(AgentActionType.TOOL_CALL, tool_name="calibrate", arguments={"raw_val": raw, "offset": 5.0})
    if len(history) == 2:
        calibrated = history[1].tool_result.output
        return AgentAction(AgentActionType.FINISH, output={"calibrated_reading": calibrated})
    return AgentAction(AgentActionType.FAIL)

# 3. Execute via Agent
bridge = ToolOrchestratorBridge(registry)
agent = Agent(bridge=bridge, planner=ScriptedPlanner(plan_chain), max_steps=5, max_tool_calls=5)

result = agent.run("Calibrate sensor A reading")

print(f"Agent Status: {result.status.value}")   # completed
print(f"Total Steps: {result.total_steps}")     # 3
print(f"Tool Calls: {result.total_tool_calls}") # 2
print(f"Final Output: {result.output}")         # {'calibrated_reading': 55.0}
```

### 3. Autonomous Deliberation with LLMPlanner & GeminiProvider

```python
from shar import Agent, ToolOrchestratorBridge, ToolParameter, ToolRegistry, ToolSpec
from shar.llm import GeminiProvider, LLMPlanner

# 1. Register permission-governed tools
registry = ToolRegistry()
registry.register(ToolSpec(
    name="calculate_tax",
    description="Calculates sales tax for an amount and rate",
    callable=lambda amount, rate: round(amount * rate, 2),
    parameters=(
        ToolParameter(name="amount", type=float, description="Subtotal amount"),
        ToolParameter(name="rate", type=float, description="Tax rate decimal"),
    ),
    required_permissions=frozenset({"financial_operations"}),
    is_idempotent=True,
))

# 2. Initialize standard-library GeminiProvider and LLMPlanner
provider = GeminiProvider(model="gemini-3.6-flash")
planner = LLMPlanner(provider=provider, max_history_steps=5, timeout_seconds=30.0)

# 3. Initialize Agent with verification boundary
bridge = ToolOrchestratorBridge(registry)
agent = Agent(
    bridge=bridge,
    planner=planner,
    max_steps=4,
    max_tool_calls=2,
    goal_verifier=lambda out: "16.5" in str(out) or out == 16.5,
)

# 4. Run agent with explicit caller permissions
result = agent.run(
    goal="Calculate tax on 150.0 at a 0.11 rate and provide the final amount.",
    caller_permissions=frozenset({"financial_operations"}),
)

print(f"Success: {result.is_success}")           # True
print(f"Verified: {result.is_verified}")         # True
print(f"Output: {result.output}")               # 16.5
```

---

## Known Scope Boundaries & Limitations

1. **Sequential Tool Deliberation**: The current agent loop processes one tool call per deliberation step. Parallel tool calls (multiple function calls emitted in a single turn) are currently rejected as unsupported by `LLMPlanner`.
2. **Model Identifier Overrides**: The default model is `gemini-3.8-flash`. In environments with quota restrictions on preview models, alternative available models (such as `gemini-3.6-flash`) should be passed explicitly when initializing `GeminiProvider(model=...)`.
3. **Offline Mocks vs. Live API Behavior**: Offline tests verify structural adherence, encoding, and error classification with synthetic payloads. Live API latency, reasoning token consumption, and model availability depend on Google's remote service.
4. **CPython Thread Cancellation**: In accordance with CPython thread execution mechanics, worker threads that encounter blocking system I/O cannot be forcibly terminated on timeout; `TaskRunner` reliably flags the timeout, logs the zombie thread warning, and prevents downstream corruption.

---

## License

This project is developed as an educational portfolio and technical showcase project. See repository settings for distribution permissions.
