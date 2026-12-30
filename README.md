# Self-Healing Agent Runtime (SHAR)

A deterministic Python runtime for resilient task execution, automated failure classification, bounded self-healing recovery orchestration, semantic output verification, permission-controlled tool calling, agent coordination, and provider-independent LLM planning—paired with an optional local observability dashboard.

The core runtime (`src/shar`) is built with **zero third-party runtime dependencies**, using only the Python Standard Library (`>= 3.11`) so execution boundaries, recovery safety gates, and HTTP provider adapters remain inspectable and reproducible.

---

## Problem Statement & Motivation

Agent frameworks frequently couple LLM deliberation directly to unconstrained tool execution, conflate raw execution completion with semantic output correctness, retry unsafe non-idempotent operations, or hide control flow behind heavy third-party abstractions.

SHAR addresses these risks through explicit defense-in-depth boundaries:
1. **Safety & Permission Isolation**: Tools declare typed parameter schemas (`ToolParameter`) and caller permissions (`required_permissions`), verified both when listing tools and immediately before execution inside `ToolOrchestratorBridge`.
2. **Deterministic Self-Healing**: `FailureDetector` and `DiagnosisEngine` classify failures and diagnose root causes offline; `RecoveryPolicy` gates retries and fallbacks behind idempotency, timeout-safety, retry-cap, and wall-clock budget checks.
3. **Decoupled Output Verification**: Raw execution success (`TaskOutcome.SUCCESS`) is kept distinct from semantic correctness (`VerificationStatus.VERIFIED` via `OutputVerifier` and `Agent` goal verification).
4. **Provider-Agnostic LLM Deliberation**: `LLMPlanner` interacts through the `LLMProvider` protocol inside bounded `max_steps` and `max_tool_calls` caps, enforcing credential sanitization (`shar.security`) and preserving multi-turn Gemini `thought_signature` tokens.
5. **Visual Runtime Observability (Optional Dashboard)**: A local Python HTTP adapter (`dashboard/backend`) and React + Vite + TypeScript console (`dashboard/frontend`) execute real SHAR orchestration runs and inspect genuine attempt records, policy decisions, verification verdicts, and structured JSON logs without adding runtime dependencies to `src/shar`.

---

## Architecture Overview

SHAR separates deterministic task recovery, tool permission governance, agent planning, and optional UI visualization into isolated layers:

```mermaid
flowchart TD
    UI["Optional React Dashboard (dashboard/frontend)"] -->|"HTTP /api (Vite Proxy)"| API["Local HTTP API Adapter (dashboard/backend)"]
    Host["Host Application / CLI"] --> Agent["Agent Coordination Layer (Agent, ScriptedPlanner / LLMPlanner)"]
    Agent -->|"Tool Listing & Invocation"| Bridge["Tool Integration Layer (ToolOrchestratorBridge, ToolRegistry)"]
    Agent -->|"Deliberation (LLMPlanner only)"| Provider["LLM Provider Layer (LLMProvider / GeminiProvider)"]
    Provider -->|"HTTPS REST + x-goog-api-key"| Gemini["External Gemini API (Optional Live Mode)"]
    API -->|"run_scenario()"| Orchestrator
    Bridge -->|"execute(Task)"| Orchestrator["RecoveryOrchestrator"]
    Orchestrator --> Runner["TaskRunner (ThreadPoolExecutor)"]
    Orchestrator --> Detector["FailureDetector"]
    Detector --> Diagnosis["DiagnosisEngine"]
    Diagnosis --> Policy["RecoveryPolicy (Safety Gates)"]
    Orchestrator --> Verifier["OutputVerifier"]
    Orchestrator -.->|"Observational Only"| Memory["RecoveryMemory (Bounded FIFO)"]
```

### Recovery Execution & Decision Flow

```mermaid
flowchart LR
    Start["Task Submitted"] --> Run["Attempt via TaskRunner"]
    Run -->|Success| Verify["OutputVerifier Check"]
    Verify --> Done["Return RecoveryResult (with VerificationResult)"]
    Run -->|Failure / Timeout / Validation Error| Classify["FailureDetector (TRANSIENT / PERMANENT / UNKNOWN)"]
    Classify --> Diagnose["DiagnosisEngine (Root Cause & Confidence)"]
    Diagnose --> Gate{"RecoveryPolicy Safety Gates"}
    Gate -->|"Retryable + Idempotent + Timeout Safe + Within Retries & Budget"| Sleep["Backoff (+ Optional Jitter)"] --> Run
    Gate -->|"Fallback Configured & Depth <= max_fallback_depth"| Fallback["Delegate to Fallback Task"]
    Gate -->|"Permanent / Non-Idempotent / Unsafe Timeout / Budget or Retries Exhausted"| Terminal["Halt & Return Terminal Failure Status"]
```

### Component Responsibilities

| Component | Module | Responsibility |
| :--- | :--- | :--- |
| **Task Execution** | `shar.runner` (`TaskRunner`) | Dispatches callables (with optional `timeout_seconds` and output `validator`) in a `ThreadPoolExecutor`. Explicitly tracks that CPython cannot forcibly kill blocked worker threads upon timeout. |
| **Failure Detection** | `shar.detector` (`FailureDetector`) | Classifies failures into `TRANSIENT`, `PERMANENT`, or `UNKNOWN` using exact exception registries (`DEFAULT_TRANSIENT_EXCEPTIONS`, `DEFAULT_PERMANENT_EXCEPTIONS`) plus timeout/validation states. |
| **Diagnosis Engine** | `shar.diagnosis` (`DiagnosisEngine`) | Maps classification and `DiagnosticContext` into structured `Diagnosis` objects (`root_cause`, `confidence`, `description`, `missing_info`) offline. |
| **Recovery Policy** | `shar.policy` (`RecoveryPolicy`) | Evaluates safety gates (category, `is_idempotent`, `safe_to_retry_on_timeout`, `max_retries`, cumulative `recovery_budget_seconds`) and computes exponential backoff with optional jitter. Never executes tasks or sleeps itself. |
| **Orchestrator** | `shar.orchestrator` (`RecoveryOrchestrator`) | Drives the attempt loop, executes backoff sleeps, manages bounded fallback delegation (`max_fallback_depth`, default `1`), runs verification, and records attempt history. |
| **Verification & Memory** | `shar.verifier`, `shar.memory` | `OutputVerifier` enforces strict boolean verification invariants (`VERIFIED`, `FAILED`, `INCONCLUSIVE`, `UNVERIFIED`). `RecoveryMemory` maintains a thread-safe bounded FIFO log for observation only—it never alters policy decisions. |
| **Tool Integration** | `shar.tools` | `ToolParameter`, `ToolSpec`, `ToolRegistry`, and `ToolOrchestratorBridge` validate arguments (rejecting `bool` as `int`), recheck caller permissions at execution time, and check fallback permissions independently. |
| **Agent Layer** | `shar.agent` | `Agent` coordinates multi-step execution via `bridge.list_tools()` and `bridge.execute()`, enforcing `max_steps` and `max_tool_calls`, and distinguishing tool verification from `goal_verifier`. Supports `ScriptedPlanner` and `LLMPlanner`. |
| **LLM & Gemini Layer** | `shar.llm` | `LLMProvider` protocol, immutable `LLMMessage` / `LLMResponse` / `FunctionCall` models, bounded `LLMPlanner`, and standard-library `GeminiProvider` (`urllib.request`, `x-goog-api-key` header, `thought_signature` round-trip preservation, 10 MB response cap). |
| **Security & Logging** | `shar.security`, `shar.logger` | Structured `JsonFormatter` preserving correlation IDs and safe extra fields while redacting API keys, tokens, Bearer headers, and JSON-quoted credentials across logs and `LLMError` messages. |
| **Dashboard Backend** | `dashboard/backend/` | Standard-library `ThreadingHTTPServer` bound strictly to `127.0.0.1` (`scenarios.py`, `serializer.py`, `server.py`) capturing run-scoped `JsonFormatter` logs and serializing genuine `RecoveryResult` objects. |
| **Dashboard Frontend** | `dashboard/frontend/` | React + Vite + TypeScript dark-console UI displaying overview metrics, scenario runner, interactive recovery timeline, failure/diagnosis/policy inspector, verification output, and searchable structured logs. |

---

## Implemented vs. Demonstration vs. Planned Scope

* **Implemented Core Runtime (`src/shar/`)**: Deterministic execution, failure classification, diagnosis, gated recovery policies, bounded fallback, verification, observational recovery memory, permissioned tools, `ScriptedPlanner`, `LLMPlanner`, `GeminiProvider`, and credential sanitization.
* **Deterministic Dashboard Demonstration (`dashboard/`)**: Runs offline scenarios through real SHAR runtime components (`source: "real_shar_runtime"`). Scenario definitions are marked `is_demonstration: true` so demonstration inputs are clearly separated from real runtime execution traces and logs.
* **Optional Live Gemini Mode (`scripts/gemini_smoke_test.py`)**: Manual verification utility for live Gemini text generation and single-tool calling. Disabled by default and never executed during automated offline tests.
* **Not Yet Implemented / Planned**: Additional dashboard scenarios (permanent failure, fallback, timeout, verification failure), automated browser E2E UI tests, parallel multi-tool calling in `LLMPlanner`, and interactive custom-task/live-LLM controls in the dashboard UI.

---

## Project Structure

```text
self-healing-agent-runtime/
├── AGENTS.md                        # Coding conventions & invariants for AI coding agents
├── README.md                        # Project overview, usage, dashboard, and testing guide
├── pyproject.toml                   # Python package metadata (zero runtime dependencies) and pytest config
├── .gitignore
├── docs/
│   └── DEVELOPMENT_HANDOVER.md      # Technical architecture & OpenAI Codex handover guide
├── benchmarks/
│   ├── run_benchmark.py             # 11-workload deterministic 3-baseline benchmark harness
│   └── results/                     # Generated benchmark JSON output (git-ignored)
├── dashboard/
│   ├── __init__.py
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── scenarios.py             # Deterministic runtime scenarios with run-scoped JSON logging
│   │   ├── serializer.py            # JSON serialization for RecoveryResult & diagnostic artifacts
│   │   └── server.py                # 127.0.0.1 HTTP API adapter (/api/health, /api/scenarios, /api/run)
│   └── frontend/
│       ├── index.html
│       ├── package.json             # React, Vite, TypeScript, lucide-react
│       ├── package-lock.json        # Pinned frontend dependency lockfile
│       ├── tsconfig.json
│       ├── vite.config.ts           # Dev server (127.0.0.1:5173) + /api proxy to 127.0.0.1:8000
│       └── src/
│           ├── api.ts               # Typed API client & DashboardApiError
│           ├── App.tsx              # Main dashboard container & state orchestration
│           ├── main.tsx             # React mount entrypoint
│           ├── styles.css           # Dark developer-console styling
│           ├── types.ts             # TypeScript interfaces matching serializer.py
│           └── components/
│               ├── OverviewCards.tsx
│               ├── ScenarioRunner.tsx
│               ├── RecoveryTimeline.tsx
│               ├── FailureDiagnosisPolicy.tsx
│               ├── VerificationPanel.tsx
│               └── StructuredLogsPanel.tsx
├── scripts/
│   └── gemini_smoke_test.py         # Optional manual live Gemini smoke test (text & tool modes)
├── src/
│   ├── main.py                      # Minimal TaskRunner CLI example
│   └── shar/
│       ├── __init__.py
│       ├── agent.py                 # Agent, AgentPlanner, ScriptedPlanner, AgentAction, AgentResult
│       ├── detector.py              # FailureDetector & exception registries
│       ├── diagnosis.py             # DiagnosisEngine
│       ├── logger.py                # Structured JsonFormatter & setup_logger
│       ├── memory.py                # Observational RecoveryMemory
│       ├── models.py                # Core dataclasses & status enums
│       ├── orchestrator.py          # RecoveryOrchestrator loop controller
│       ├── policy.py                # RecoveryPolicy safety gates & backoff calculator
│       ├── runner.py                # TaskRunner & timeout execution boundary
│       ├── security.py              # Credential & sensitive metadata redaction
│       ├── tools.py                 # ToolParameter, ToolSpec, ToolRegistry, ToolOrchestratorBridge
│       ├── verifier.py              # OutputVerifier
│       └── llm/
│           ├── __init__.py
│           ├── gemini.py            # Standard-library GeminiProvider & thought_signature preservation
│           ├── models.py            # Normalized LLM models & sanitized LLMError hierarchy
│           ├── planner.py           # Bounded provider-independent LLMPlanner
│           └── provider.py          # LLMProvider protocol
└── tests/                           # 469 offline unit, scenario, API, and regression tests
    ├── test_agent.py
    ├── test_benchmark_metrics.py
    ├── test_dashboard_api.py
    ├── test_detector.py
    ├── test_diagnosis.py
    ├── test_evaluation_scenarios.py
    ├── test_gemini_provider.py
    ├── test_llm_models.py
    ├── test_llm_planner.py
    ├── test_logger.py
    ├── test_memory.py
    ├── test_orchestrator.py
    ├── test_policy.py
    ├── test_recovery_models.py
    ├── test_runner.py
    ├── test_smoke_test.py
    ├── test_tools.py
    └── test_verifier.py
```

---

## Prerequisites & Setup

### Prerequisites
* **Python `>= 3.11`** (verified on Python 3.14.3 on Windows).
* **Node.js & npm** (for the optional React dashboard; verified with Node `v24.19.0` / npm `11.17.0`).

### 1. Python Environment Setup

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# Linux / macOS equivalent:
# source .venv/bin/activate

# Install test dependency (SHAR core requires zero external runtime dependencies)
.venv\Scripts\python -m pip install "pytest>=8.0"
```

### 2. Frontend Dashboard Setup (Optional)

```powershell
npm --prefix dashboard/frontend install
```

To build the production TypeScript & Vite bundle:

```powershell
npm --prefix dashboard/frontend run build
```

---

## Launching the Local SHAR Dashboard

The dashboard runs as two local loopback processes communicating over `/api` via Vite's development proxy (`http://127.0.0.1:5173` → `http://127.0.0.1:8000`).

### 1. Start the Python Dashboard Backend API

```powershell
.venv\Scripts\python -m dashboard.backend.server
```

Optional port override (`127.0.0.1` binding is enforced in code and cannot be overridden to a public interface):

```powershell
.venv\Scripts\python -m dashboard.backend.server --port 8000
```

### 2. Start the React + Vite Frontend

In a second terminal:

```powershell
npm --prefix dashboard/frontend run dev
```

Open `http://127.0.0.1:5173` in your browser.

### 3. Using the Dashboard

1. Confirm the **Runtime API** overview card reports `Connected` (`SHAR v0.1.0`, `mode: offline_deterministic`).
2. Select a scenario in **Scenario Runner** and click **Run Selected Scenario**.
3. Inspect the real runtime trace returned from `POST /api/run`:
   * **Overview Cards**: execution status, total attempts, total elapsed time, and verification status.
   * **Recovery Timeline**: step-by-step chronological attempts; click any attempt card to focus diagnostics.
   * **Failure, Diagnosis & Recovery Policy**: inspected attempt's `ClassificationResult`, `Diagnosis` (`root_cause`, `confidence`, `description`, `missing_info`), and `RecoveryDecision` (`action`, `delay_seconds`, `is_safe_to_retry`, budget flags).
   * **Output Verification & Final Result**: `OutputVerifier` verdict (`verified`, verifier function name, reason) and serialized `final_result`.
   * **Structured Execution Logs**: real `JsonFormatter` log entries filterable by severity (`ALL`, `INFO`, `WARNING`, `ERROR`) and search query, with expandable raw JSON payloads.

### Available Demonstration Scenarios

| Scenario ID | Title | Runtime Flow |
| :--- | :--- | :--- |
| `transient_retry_success` | Transient Failure -> Permitted Retry -> Verified Recovery | Runs idempotent `sync_inventory_records`: Attempt 1 raises `ConnectionError` → `FailureDetector` (`transient`) → `DiagnosisEngine` (`network_connectivity`) → `RecoveryPolicy` authorizes `retry` (`0.02s` backoff) → Attempt 2 succeeds → `OutputVerifier` (`verify_sync_output`) returns `verified`. |

### Dashboard API Endpoints

| Method & Path | Purpose | Response Highlights |
| :--- | :--- | :--- |
| `GET /api/health` | Runtime readiness probe | `{"status": "ok", "runtime": "shar", "version": "0.1.0", "python_version": "...", "mode": "offline_deterministic"}` |
| `GET /api/scenarios` | Lists registered scenarios | `{"scenarios": [{scenario_id, title, description, expected_flow, is_demonstration}]}` |
| `POST /api/run` | Executes `{"scenario_id": "..."}` in SHAR | Returns `{"source": "real_shar_runtime", "scenario": ..., "task_config": ..., "recovery_result": ..., "logs": [...]}` (or `400`/`404` JSON errors for malformed requests or unknown IDs) |

---

## Testing & Verification

All unit, scenario, agent, provider, and dashboard backend tests run **100% offline** using synthetic callables, mock HTTP transports, and loopback test servers.

### Run the Complete Python Test Suite
Latest verified baseline: **469 passed, 0 failed**.

```powershell
.venv\Scripts\python -m pytest -q
```

Run targeted suites:

```powershell
# Dashboard backend & HTTP API integration tests
.venv\Scripts\python -m pytest tests/test_dashboard_api.py -v

# LLM, agent, and tool permission tests
.venv\Scripts\python -m pytest tests/test_llm_models.py tests/test_llm_planner.py tests/test_gemini_provider.py tests/test_agent.py tests/test_tools.py -v
```

### Verify Frontend Compilation & Bundle

```powershell
npm --prefix dashboard/frontend run build
```

---

## Benchmarks

SHAR includes a deterministic 11-workload evaluation harness ([`benchmarks/run_benchmark.py`](benchmarks/run_benchmark.py)) comparing three operational configurations:
* **Baseline A (Unassisted)**: Single-attempt `TaskRunner` execution without retries, fallbacks, or policy gating.
* **Baseline B (Self-Healing)**: Full `RecoveryOrchestrator` pipeline (retries, backoff, fallback, `OutputVerifier`) with memory disabled.
* **Baseline C (SHAR + Observational Memory)**: Full `RecoveryOrchestrator` pipeline with `RecoveryMemory` enabled.

Run the benchmark:

```powershell
.venv\Scripts\python benchmarks/run_benchmark.py
```

Observed benchmark metrics recorded on the 11 deterministic project workloads:
* **Baseline A**: `5 / 11` execution success (`45.45%`), `2 / 11` verified success (`18.18%`), `0 / 6` eligible recoveries (`0.00%`), `1.00` average attempts.
* **Baseline B & Baseline C (identical results)**: `7 / 11` execution success (`63.64%`), `4 / 11` verified success (`36.36%`), `2 / 6` eligible recoveries (`33.33%`), `1 / 1` fallback recovery (`100.00%`), `1.36` average attempts, `+18.18%` execution and verified gain over Baseline A. Baseline C recorded `4` `RecoveryMemory` entries with zero change to execution counts or verification outcomes (`b_and_c_identical_execution = true`, `b_and_c_identical_verification = true`).

*Benchmark scope note: These numbers reflect the 11 synthetic project workloads designed to test recovery paths and safety gates, not external production workloads.*

---

## Optional Live Gemini Smoke Testing

[`scripts/gemini_smoke_test.py`](scripts/gemini_smoke_test.py) provides manual live connectivity and multi-turn tool-calling verification against the Google Gemini API.

```powershell
# Set API key in current session only (never commit credentials)
$env:GEMINI_API_KEY = "your-api-key-here"

# Optional model override precedence: --model CLI > GEMINI_MODEL env var > gemini-3.8-flash default
$env:GEMINI_MODEL = "gemini-3.6-flash"

# Single-turn text smoke test
.venv\Scripts\python scripts/gemini_smoke_test.py text --model gemini-3.6-flash

# Bounded multi-turn tool-calling smoke test (add_integers with math_operations permission)
.venv\Scripts\python scripts/gemini_smoke_test.py tool --model gemini-3.6-flash
```

**Recorded Live Verification (Gemini 3.6 Flash)**:
* Executed `add_integers(18, 24)` → `42` under the `math_operations` permission, preserved `thought_signature` across the follow-up turn, and returned final agent status `completed (verified=True)` across `2` steps and `1` tool call. (Note: `add_integers` in the smoke test uses goal-level verification rather than a per-tool verifier.)

---

## Current Limitations

1. **Sequential Single-Tool Deliberation**: `LLMPlanner` processes one tool call per step and explicitly rejects multi-call parallel responses.
2. **Single Dashboard Scenario**: `dashboard/backend/scenarios.py` currently registers one demonstration scenario (`transient_retry_success`).
3. **No Automated Frontend Browser/UI Tests**: The TypeScript compiler (`tsc -b`), Vite production build, backend API tests, and proxy round-trips are verified; dedicated React component or Playwright browser tests are not yet implemented.
4. **CPython Thread Termination Constraint**: Worker threads blocked on synchronous I/O cannot be forcibly killed on timeout; `TaskRunner` marks the task `TIMEOUT`, logs the limitation, and relies on `RecoveryPolicy` (`safe_to_retry_on_timeout`) to prevent unsafe duplicate retries.
5. **Live LLM Model & Quota Dependence**: Default `gemini-3.8-flash` may require explicit `--model` / `GEMINI_MODEL` overrides depending on account access and quota availability.

---

## Handover & Future Development

For architecture deep-dives, engineering rationale, invariants, and prioritized next steps when continuing development (including in OpenAI Codex), see:
* [`docs/DEVELOPMENT_HANDOVER.md`](docs/DEVELOPMENT_HANDOVER.md) — Complete engineering handover reference
* [`AGENTS.md`](AGENTS.md) — Repository rules, commands, and invariants for coding agents

### Suggested Next Steps
1. Expand `dashboard/backend/scenarios.py` with additional deterministic scenarios (permanent failure halt, non-idempotent block, fallback recovery, timeout gate, and verification failure).
2. Add frontend unit/integration tests (e.g., Vitest + React Testing Library) and optional browser E2E smoke checks.
3. Evaluate controlled support for parallel tool calls or configurable dashboard scenario parameters without weakening permission/idempotency gates.
4. Add tool-level `verifier` assertions to more demonstration workflows alongside goal-level verification.

---

## License

Developed as an individual portfolio and engineering systems project. See repository settings for licensing terms.
