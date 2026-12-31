# SHAR — Development & Codex Handover Document

## 1. Project Objective & Current Status

**Self-Healing Agent Runtime (SHAR)** is an individual systems/AI engineering project implementing a deterministic, dependency-free Python runtime for bounded agent execution, failure detection, root-cause diagnosis, policy-gated recovery (retry/backoff/fallback), semantic output verification, permission-controlled tool calling, provider-independent LLM planning, and local observability.

### Completed Work
- **Core Runtime & Failure Management (`src/shar/`)**: `Task`, `TaskResult`, `TaskRunner`, `FailureDetector`, `DiagnosisEngine`, `RecoveryPolicy`, `RecoveryOrchestrator`, `OutputVerifier`, `RecoveryMemory`, `JsonFormatter` (`logger.py`), and `security.py`.
- **Tool & Agent Layer (`src/shar/tools.py`, `src/shar/agent.py`)**: `ToolParameter`, `ToolSpec`, `ToolRegistry`, `ToolOrchestratorBridge` (including public `list_tools(caller_permissions=...)`), `Agent`, `AgentPlanner`, `ScriptedPlanner`, `AgentAction`, `AgentStep`, and `AgentResult`.
- **LLM & Gemini Layer (`src/shar/llm/`)**: `LLMProvider` protocol, `LLMMessage`, `LLMResponse`, `FunctionCall`, `LLMPlanner` (with fenced-JSON parsing and retrospective-prose false-positive guards), and standard-library `GeminiProvider` (`urllib.request`, `x-goog-api-key` header, `thought_signature` preservation, 10 MB response cap).
- The local dashboard serves a prebuilt UI plus 17 offline scenarios, an agent workspace and a benchmark view. See the README for launch steps and measured results.
- Browser tests live in `dashboard/frontend/e2e`. Python integration checks live in `tests/test_dashboard_api.py`.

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
| **Dashboard UI** | `dashboard/frontend/src/*` | Typed client (`api.ts`, `types.ts`) and React components rendering real runtime execution traces without fabricated data. |

---

## 3. Runtime Execution & Recovery Decision Flow

### Runtime Execution Flow
1. Caller submits `Task` directly to `RecoveryOrchestrator.execute(task)` OR submits a goal to `Agent.run(goal, caller_permissions=...)`.
2. In `Agent.run()`:
   - Calls `self._bridge.list_tools(caller_permissions=caller_permissions)` (never bypassing the bridge to access `ToolRegistry` internals).
   - Calls `planner.plan(goal, available_tools, history)`.
   - Checks `max_steps` and `max_tool_calls`; if a `TOOL_CALL` is returned, invokes `bridge.execute_tool(...)`.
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
     - Computes exponential delay (`backoff_base_delay * backoff_factor ** (attempt_number - 1)` capped by `backoff_max_delay`, plus optional jitter) and halts if `elapsed_recovery_seconds + delay >= recovery_budget_seconds`.
   - If `RecoveryAction.FALLBACK` is selected and `fallback_depth < max_fallback_depth`, executes `task.fallback` via bounded delegation.
4. Optionally records terminal summary in `RecoveryMemory` inside a `try/except` observation wrapper that cannot fail execution or alter decisions.

---

## 4. Local API

The server accepts JSON control requests up to 64 KiB. Bind only to 127.0.0.1. The default port is 8000. The prebuilt UI and API use the same origin.

| Method and path | Parameters | Result |
| --- | --- | --- |
| GET /api/health | None | Runtime version, Python version and live availability |
| GET /api/scenarios | None | Ordered scenario metadata |
| POST /api/run | `{"scenario_id":"late_recovery","adaptive":true}` | Scenario, configuration, recovery, captured JSON logs and guard state |
| POST /api/compare | `{"scenario_id":"late_recovery"}` | Three independent runs with policy names and individual logs |
| POST /api/agent | `{"planner":"scripted"}` or `{"planner":"gemini"}` | Planner, steps, nested recovery, answer and goal verdict |
| POST /api/benchmark | `{}` | Per-workflow results, metrics and invariance checks |

A Gemini request needs an enabled server, credentials, model and the X-SHAR-Live header set to confirm. The header records UI intent. It is not authentication. A nonblocking lock serializes benchmark and agent work. Concurrent requests to those routes receive 409. Benchmark runs use a separate Python process and temporary report folder so logger settings cannot affect concurrent scenarios.

## 5. Implementation decisions

- The lab now includes a timeout case beyond the 16 benchmark workloads. The timeout task waits briefly on a local event. The deadline returns control before the wait finishes. It cannot mutate external state and SHAR blocks a second attempt.
- Comparison creates a fresh task, logger and correlation ID per policy. The single-attempt configuration removes fallback and sets the retry limit to zero. The terminal status comes from the ordinary orchestrator. The benchmark uses a dedicated baseline with its own status label.
- Tool registration, task construction and orchestrator invocation share a configuration check. Retry counts require integers, safety flags require booleans and timing values must be finite. This rejects strings such as `"false"` before they can authorize a retry. Huge exponential delays are capped even if exponentiation overflows.


- The optional adaptive veto runs after policy evaluation and before recording the attempt. The policy log can show an initially authorized retry followed by an adaptive warning. The final attempt decision governs execution. No prior runs enter the decision.
- The dashboard discards its trace before each request and resets it on scenario or policy changes. Only a successful response enables export.
- The CLI benchmark uses a simulated clock for delays. The dashboard lab uses actual elapsed time. Treat timings from the two as separate measurements.
- Source edits require rebuilding the frontend before the packaged server reflects them. The development server hot reloads source edits.
- The standard timeout, fallback depth, typed permission checks and observational memory boundaries are unchanged. Refer to the README for remaining limitations.

## 6. Key Engineering Decisions, Invariants & Known Technical Debt

1. **Zero Runtime Dependencies in `src/shar/`**: Kept strictly on Python Standard Library (`pyproject.toml` has `dependencies = []`). Dashboard UI dependencies remain isolated under `dashboard/frontend/package.json`.
2. **Observational Memory Invariance**: Verified in tests and benchmarks (Baselines B and C yield identical execution and verification outcomes). Do not couple `RecoveryMemory` directly into `RecoveryPolicy` gates without explicit design review.
3. **Strict `bool` Rejection in `ToolParameter`**: Python treats `bool` as a subclass of `int`; `shar.tools._validate_type` rejects `bool` for `int`/`float` parameters so tool schema checks cannot silently coerce booleans.
4. **Honest Timeout Semantics**: `TaskRunner` cannot forcibly terminate synchronous CPython threads on timeout. `RecoveryPolicy` forbids retrying timeouts unless `safe_to_retry_on_timeout=True`.
5. **Gemini Multi-Turn `thought_signature`**: Carried across `FunctionCall` -> `AgentAction` -> `LLMPlanner` history -> `GeminiProvider` outbound `functionCall` parts (`repr=False`, omitted from user-facing logs/outputs) to satisfy Gemini thinking-model continuation checks.
6. **Dashboard Encapsulation & Isolation**: `dashboard/backend/scenarios.py` instantiates dedicated non-propagating loggers per run and cleans up `StreamHandler` in `finally:` so repeated runs cannot leak handlers across executions.
7. **Security & Credential Hygiene**: API keys must only pass via `x-goog-api-key` header (never query params); `shar.security.sanitize_credentials` scrubs tokens/secrets across logs, `LLMError` messages, and serialized metadata. Never log or commit `.env` files or raw credentials.


## Web workspace v6

The independent `web/` directory contains the React workspace, its TypeScript runtime, and the Gemini route. Run `npm ci`, `npm test`, `npm run typecheck` and `npm run build` from that directory with Node 24. The standalone Next.js host serves the same application code as the public worker. Platform configuration and deployment credentials stay outside this repository.

Local commands in the browser use the same dispatcher as the API. The web tests compare 64 status, verification and attempt-count triples with a Python fixture. When changing recovery policy, compare fresh Python results before updating that fixture. The web and Python implementations are independent. A Git push does not republish the live workspace.
