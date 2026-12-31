# AGENTS.md

Instructions and repository invariants for AI coding agents (including OpenAI Codex) working in `self-healing-agent-runtime`.

## Repository Structure

- `src/shar/` — Core Self-Healing Agent Runtime Python package (zero third-party runtime dependencies).
  - `models.py`, `runner.py`, `detector.py`, `diagnosis.py`, `policy.py`, `orchestrator.py`, `verifier.py`, `memory.py`, `tools.py`, `agent.py`, `logger.py`, `security.py`
  - `src/shar/llm/` — `provider.py`, `models.py`, `planner.py`, `gemini.py`
- `dashboard/backend/` — Optional local loopback (`127.0.0.1`) standard-library HTTP API wrapping real SHAR runs (`scenarios.py`, `serializer.py`, `server.py`).
- `dashboard/frontend/` — Optional React + Vite + TypeScript UI (`package-lock.json` pinned; `/api` proxied to `http://127.0.0.1:8000`).
- `web/` — Independent TypeScript workspace and Gemini API handler. Keep its Node dependencies here. Run `npm ci`, `npm test`, `npm run typecheck` and `npm run build` in this directory.
- `tests/` — Offline pytest suite covering runtime, LLM planner/provider, security redaction, benchmarks, smoke CLI, and dashboard backend.
- `benchmarks/` — Deterministic 16-workload 4-configuration evaluation harness (`run_benchmark.py`).
- `scripts/` — Manual live Gemini smoke test utility (`gemini_smoke_test.py`).
- `docs/DEVELOPMENT_HANDOVER.md` — Detailed engineering reference and roadmap.

## Development & Verification Commands

- **Run full offline Python tests:** `.venv\Scripts\python -m pytest -q`
- **Run targeted tests:** `.venv\Scripts\python -m pytest tests/test_dashboard_api.py -v`
- **Run benchmark harness:** `.venv\Scripts\python benchmarks/run_benchmark.py`
- **Launch dashboard backend API:** `.venv\Scripts\python -m dashboard.backend.server`
- **Install frontend dependencies (from lockfile):** `npm --prefix dashboard/frontend install`
- **Typecheck & build frontend:** `npm --prefix dashboard/frontend run build`
- **Launch frontend dev server:** `npm --prefix dashboard/frontend run dev`

*(On Linux/macOS environments, use `.venv/bin/python` instead of `.venv\Scripts\python`.)*

## Core Architectural Invariants & Rules

1. **Zero Core Runtime Dependencies:** Do NOT add third-party packages to `pyproject.toml` `[project].dependencies` or import external libraries inside `src/shar/`. Keep `src/shar/` Python `>= 3.11` Standard Library only.
2. **Isolate Dashboard Dependencies:** Keep local dashboard dependencies inside `dashboard/frontend/` and web workspace dependencies inside `web/`. Do not couple `src/shar/` to `dashboard/`.
3. **Genuine Runtime Results Only:** The dashboard and benchmarks must execute real SHAR runtime components (`RecoveryOrchestrator`, `TaskRunner`, `JsonFormatter`, etc.). Never fabricate mock runtime traces, logs, metrics, or verification outcomes as real outputs. Clearly mark demonstration inputs (`is_demonstration: true`).
4. **Preserve Bounded Recovery & Safety Gates:**
   - Never retry operations unless `Task.is_idempotent=True`.
   - Never retry timeouts unless `Task.safe_to_retry_on_timeout=True`.
   - Respect `max_retries`, cumulative `recovery_budget_seconds`, and `max_fallback_depth`.
   - Keep `RecoveryMemory` strictly observational so it never alters `RecoveryPolicy` decisions.
   - Preserve separation between tool-level verification, goal-level verification, and raw execution outcome.
   - Keep `Agent` using `ToolOrchestratorBridge.list_tools()` / `execute_tool()` rather than bypassing the bridge to access registry internals.
5. **Minimal, Focused Changes:** Avoid unnecessary architectural rewrites, speculative abstractions, or unrelated refactoring.
6. **Regression Tests Required:** Add focused offline deterministic tests in `tests/` for every bug fix or behavior change. Do not make live network/Gemini API calls in automated tests.
7. **Credential & Hygiene Discipline:**
   - Never commit API keys, tokens, `.env` files, `node_modules/`, `dist/`, `*.tsbuildinfo`, `.venv/`, or `__pycache__/`.
   - Route user-facing errors, exceptions, and logs through `shar.security` credential sanitization and never pass API keys in URLs.
   - Retain `dashboard/frontend/package-lock.json` in version control.
8. **Explain Significant Decisions:** Document architectural trade-offs or invariant changes concisely in code docstrings, tests, and `docs/DEVELOPMENT_HANDOVER.md`.
