# SHAR — Development & Codex Handover Document

## 1. Project Objective & Current Status

**Self-Healing Agent Runtime (SHAR)** is an individual systems/AI engineering project implementing a deterministic, dependency-free Python runtime for bounded agent execution, failure detection, root-cause diagnosis, policy-gated recovery (retry/backoff/fallback), semantic output verification, permission-controlled tool calling, provider-independent LLM planning, and local observability.

### Completed Work
- **Core Runtime & Failure Management (`src/shar/`)**: `Task`, `TaskResult`, `TaskRunner`, `FailureDetector`, `DiagnosisEngine`, `RecoveryPolicy`, `RecoveryOrchestrator`, `OutputVerifier`, `RecoveryMemory`, `JsonFormatter` (`logger.py`), and `security.py`.
- **Tool & Agent Layer (`src/shar/tools.py`, `src/shar/agent.py`)**: `ToolParameter`, `ToolSpec`, `ToolRegistry`, `ToolOrchestratorBridge` (including public `list_tools(caller_permissions=...)`), `Agent`, `AgentPlanner`, `ScriptedPlanner`, `AgentAction`, `AgentStep`, and `AgentResult`.
- **LLM & Gemini Layer (`src/shar/llm/`)**: `LLMProvider` protocol, `LLMMessage`, `LLMResponse`, `FunctionCall`, `LLMPlanner` (with fenced-JSON parsing and retrospective-prose false-positive guards), and standard-library `GeminiProvider` (`urllib.request`, `x-goog-api-key` header, `thought_signature` preservation, 10 MB response cap).
- **Dashboard Backend (`dashboard/backend/`)**: Minimal loopback (`127.0.0.1:8000`) HTTP API executing real SHAR scenarios (`transient_retry_success`), capturing run-scoped `JsonFormatter` logs, and serializing `RecoveryResult` payloads (`source: "real_shar_runtime"`).
- **Dashboard Frontend (`dashboard/frontend/`)**: React 19 + Vite 6 + TypeScript 5 + `lucide-react` console exposing `/api` via Vite proxy (`127.0.0.1:5173`), with 6 modular components (`OverviewCards`, `ScenarioRunner`, `RecoveryTimeline`, `FailureDiagnosisPolicy`, `VerificationPanel`, `StructuredLogsPanel`).
- **Automated Verification & Benchmarks**: 469 offline Python tests (`tests/`), 3-baseline 11-workload deterministic benchmark (`benchmarks/run_benchmark.py`), and optional Gemini smoke tests (`scripts/gemini_smoke_test.py`).

### Pending / Future Work
- Expand `dashboard/backend/scenarios.py` with additional deterministic scenarios (permanent failure halt, non-idempotent retry block, fallback recovery, timeout gate, and verification failure).
- Add automated frontend component/E2E tests (e.g., Vitest / Playwright).
- Decide if `LLMPlanner` should eventually support parallel multi-tool calls or custom dashboard scenario inputs.

---

## 2. Architecture & Component Responsibilities

| Layer | Key Modules | Core Responsibilities |
| :--- | :--- | :--- |
| **Execution** | `shar/models.py`, `shar/runner.py` | Immutable result/config contracts; `TaskRunner` executes tasks in `ThreadPoolExecutor` with optional timeout and post-return `validator`. |
| **Diagnosis** | `shar/detector.py`, `shar/diagnosis.py` | Maps exception classes (`DEFAULT_TRANSIENT_EXCEPTIONS`, `DEFAULT_PERMANENT_EXCEPTIONS`), timeouts, and validation failures to `FailureCategory` + `Diagnosis`. |
| **Recovery Control** | `shar/policy.py`, `shar/orchestrator.py` | `RecoveryPolicy.evaluate()` checks category, `is_idempotent`, `safe_to_retry_on_timeout`, `max_retries`, and wall-clock `recovery_budget_seconds`. `RecoveryOrchestrator.execute()` runs attempts, backoff sleeps, bounded fallback (`max_fallback_depth`, default `1`), and `OutputVerifier`. |
| **Verification & Memory** | `shar/verifier.py`, `shar/memory.py` | `OutputVerifier` produces `VERIFIED` / `FAILED` / `INCONCLUSIVE` / `UNVERIFIED`. `RecoveryMemory` records bounded FIFO anonymized entries strictly for observation. |
| **Tool Governance** | `shar/tools.py` | Validates arguments (strict `bool` != `int`), enforces caller permissions at listing and invocation boundaries (`ToolOrchestratorBridge.execute()`), checks fallback permissions independently, and adapts `ToolSpec` to `Task`. |
| **Agent & LLM** | `shar/agent.py`, `shar/llm/*` | `Agent.run()` calls `bridge.list_tools()`, invokes `planner.plan()`, enforces `max_steps` / `max_tool_calls`, executes tools via bridge, and verifies final goals. `LLMPlanner` translates turns to `LLMMessage` and validates returned `FunctionCall` specs. `GeminiProvider` handles Gemini REST formatting and preserves `thought_signature`. |
| **Security & Logging** | `shar/security.py`, `shar/logger.py` | `sanitize_credentials()` and `sanitize_structured_value()` redact keys, Bearer headers, `sk-` tokens, `AIza` keys, and JSON-quoted secrets; `JsonFormatter` emits structured JSON logs while preserving correlation IDs and safe extra fields. |
| **Dashboard Adapter** | `dashboard/backend/*` | `scenarios.py` runs isolated `RecoveryOrchestrator` runs with run-scoped `StringIO` log handlers; `serializer.py` converts dataclasses into JSON; `server.py` serves `ThreadingHTTPServer` on `127.0.0.1`. |
| **Dashboard UI** | `dashboard/frontend/src/*` | Typed client (`api.ts`, `types.ts`) and 6 components rendering real runtime execution traces without fabricated data. |

---

## 3. Runtime Execution & Recovery Decision Flow

### Runtime Execution Flow
1. Caller submits `Task` directly to `RecoveryOrchestrator.execute(task)` OR submits a goal to `Agent.run(goal, caller_permissions=...)`.
2. In `Agent.run()`:
   - Calls `self._bridge.list_tools(caller_permissions=caller_permissions)` (never bypassing the bridge to access `ToolRegistry` internals).
   - Calls `planner.plan(goal, available_tools, history)`.
   - Checks `max_steps` and `max_tool_calls`; if a `TOOL_CALL` is returned, invokes `bridge.execute(...)`.
   - `ToolOrchestratorBridge` re-validates primary tool permissions, fallback permissions, and typed arguments before invoking `RecoveryOrchestrator.execute(task)`.
3. On `FINISH`, `Agent` optionally evaluates `goal_verifier` separately from individual tool verifiers and returns `AgentResult`.

### Recovery Decision Flow (`RecoveryOrchestrator` + `RecoveryPolicy`)
1. Attempt 1 runs via `TaskRunner.run(task)`.
2. If `TaskOutcome.SUCCESS`: run `OutputVerifier.verify(task, result)` and return terminal `RecoveryResult` (`SUCCEEDED_FIRST_ATTEMPT` or `RECOVERED_VIA_RETRY` / `RECOVERED_VIA_FALLBACK`).
3. If failure (`EXCEPTION`, `TIMEOUT`, `VALIDATION_FAILED`):
   - `FailureDetector.classify()` determines `TRANSIENT`, `PERMANENT`, or `UNKNOWN`.
   - `DiagnosisEngine.diagnose()` builds `Diagnosis` with `root_cause` and `confidence`.
   - `RecoveryPolicy.evaluate()` gates transition:
     - Halts or considers fallback if failure is `PERMANENT` or `UNKNOWN`.
     - Halts if `task.is_idempotent` is `False`.
     - Halts if failure is `TIMEOUT` and `task.safe_to_retry_on_timeout` is `False`.
     - Halts if `(attempt_number - 1) >= task.max_retries`.
     - Computes exponential delay (`backoff_base_delay * backoff_factor ** (attempt_number - 1)` capped by `backoff_max_delay`, plus optional jitter) and halts if `elapsed_recovery_seconds + delay > recovery_budget_seconds`.
   - If `RecoveryAction.FALLBACK` is selected and `fallback_depth < max_fallback_depth`, executes `task.fallback` via bounded delegation.
4. Optionally records terminal summary in `RecoveryMemory` inside a `try/except` observation wrapper that cannot fail execution or alter decisions.

---

## 4. Dashboard API Endpoints & Payload Structure

Served exclusively on `127.0.0.1` (default port `8000`) by `dashboard.backend.server`:

- **`GET /api/health`**
  - Returns `{"status": "ok", "runtime": "shar", "version": "0.1.0", "python_version": "<py>", "mode": "offline_deterministic"}`.
- **`GET /api/scenarios`**
  - Returns `{"scenarios": [{scenario_id, title, description, expected_flow, is_demonstration}]}`.
- **`POST /api/run`**
  - Request body (max 64 KB, strict single-key validation): `{"scenario_id": "transient_retry_success"}`.
  - Success (`200 OK`):
    - `source`: `"real_shar_runtime"`
    - `scenario`: demonstration metadata (`is_demonstration: true`)
    - `task_config`: sanitized `Task` policy settings (booleans, retry caps, delays, validator/verifier presence)
    - `recovery_result`: serialized `RecoveryResult` (`status`, `is_success`, `is_verified`, `total_attempts`, `total_elapsed_ms`, `correlation_id`, `final_result`, `final_diagnosis`, `verification`, `attempts[]`)
    - `logs`: array of parsed JSON objects emitted by `shar.logger.JsonFormatter` for that exact `correlation_id`
  - Error responses: `400` (`invalid_request`, `invalid_json`), `404` (`unknown_scenario`, `not_found`), `405` (`method_not_allowed`), `413` (`payload_too_large`).

Vite (`dashboard/frontend/vite.config.ts`) listens on `127.0.0.1:5173` and proxies `/api/*` → `http://127.0.0.1:8000`.

---

## 5. Environment Setup & Exact Run Commands

### Python Environment
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install "pytest>=8.0"
```

### Run Offline Tests & Benchmarks
```powershell
# Complete Python test suite (469 tests)
.venv\Scripts\python -m pytest -q

# Specific dashboard backend tests
.venv\Scripts\python -m pytest tests/test_dashboard_api.py -v

# 11-workload 3-baseline benchmark
.venv\Scripts\python benchmarks/run_benchmark.py
```

### Dashboard Backend & Frontend
```powershell
# Install pinned frontend dependencies from package-lock.json
npm --prefix dashboard/frontend install

# Build & typecheck frontend (runs tsc -b && vite build)
npm --prefix dashboard/frontend run build

# Terminal 1: Launch dashboard HTTP API (127.0.0.1:8000)
.venv\Scripts\python -m dashboard.backend.server

# Terminal 2: Launch React + Vite UI (127.0.0.1:5173)
npm --prefix dashboard/frontend run dev
```

### Optional Live Gemini Smoke Tests (Manual Only)
```powershell
$env:GEMINI_API_KEY = "<session-api-key>"
.venv\Scripts\python scripts/gemini_smoke_test.py text --model gemini-3.6-flash
.venv\Scripts\python scripts/gemini_smoke_test.py tool --model gemini-3.6-flash
```
*(Model selection precedence: `--model` CLI > `GEMINI_MODEL` env var > `gemini-3.8-flash` default.)*

---

## 6. Key Engineering Decisions, Invariants & Known Technical Debt

1. **Zero Runtime Dependencies in `src/shar/`**: Kept strictly on Python Standard Library (`pyproject.toml` has `dependencies = []`). Dashboard UI dependencies remain isolated under `dashboard/frontend/package.json`.
2. **Observational Memory Invariance**: Verified in tests and benchmarks (Baselines B and C yield identical execution and verification outcomes). Do not couple `RecoveryMemory` directly into `RecoveryPolicy` gates without explicit design review.
3. **Strict `bool` Rejection in `ToolParameter`**: Python treats `bool` as a subclass of `int`; `shar.tools._validate_type` rejects `bool` for `int`/`float` parameters so tool schema checks cannot silently coerce booleans.
4. **Honest Timeout Semantics**: `TaskRunner` cannot forcibly terminate synchronous CPython threads on timeout. `RecoveryPolicy` forbids retrying timeouts unless `safe_to_retry_on_timeout=True`.
5. **Gemini Multi-Turn `thought_signature`**: Carried across `FunctionCall` -> `AgentAction` -> `LLMPlanner` history -> `GeminiProvider` outbound `functionCall` parts (`repr=False`, omitted from user-facing logs/outputs) to satisfy Gemini thinking-model continuation checks.
6. **Dashboard Encapsulation & Isolation**: `dashboard/backend/scenarios.py` instantiates dedicated non-propagating loggers per run and cleans up `StreamHandler` in `finally:` so repeated runs cannot leak handlers across executions.
7. **Security & Credential Hygiene**: API keys must only pass via `x-goog-api-key` header (never query params); `shar.security.sanitize_credentials` scrubs tokens/secrets across logs, `LLMError` messages, and serialized metadata. Never log or commit `.env` files or raw credentials.

### Known Technical Debt / Limitations
- **Single Dashboard Scenario**: `dashboard/backend/scenarios.py` has only `transient_retry_success`.
- **Single-Tool Limitation in `LLMPlanner`**: Parallel tool calls in one LLM turn raise a controlled planning rejection.
- **No Browser E2E Suite Yet**: `dashboard/frontend` is verified by `tsc -b`, `vite build`, and API/proxy integration probes rather than Vitest/Playwright DOM specs.
- **Windows Sandbox Note**: Running multiple heavy subprocesses concurrently under tight sandbox handle limits previously surfaced an isolated `0xc0000008` subprocess failure in `platform.platform()`, whereas standalone `.venv\Scripts\python -m pytest -q` passes consistently (`469 passed`).

---

## 7. Recommended Next Priorities for Codex

1. Add deterministic demonstration scenarios in `dashboard/backend/scenarios.py` for:
   - Permanent failure immediate stop
   - Non-idempotent retry rejection
   - Fallback delegation recovery
   - Output verification failure
2. Add Vitest + React Testing Library tests in `dashboard/frontend/` covering loading, error, empty, attempt-selection, and log-filtering states (using mocked `fetch`).
3. Keep all changes covered by offline regression tests in `tests/` and re-run both `.venv\Scripts\python -m pytest -q` and `npm --prefix dashboard/frontend run build` before committing.
