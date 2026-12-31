# SHAR · Self-Healing Agent Runtime

A Python runtime for deciding when an agent can safely repeat a failed tool call. SHAR records the cause, the recovery decision and the evidence for the final answer. Built by Pranav Birari as an individual engineering project.

**Try the contrast.** A disconnected inventory read can be repeated safely. A disconnected parcel dispatch may already have shipped the order. Open the Recovery lab to see why SHAR retries the first and stops the second.

## Try SHAR

Open the [live workspace](https://shar-pranav.pranav22171629.chatgpt.site), choose **Test recovery** and press **Run task**. The calculator fails once, retries, and returns 2,250. Inspect the trace to see why the retry was permitted. No Gemini key is needed.

| Component | Source | Purpose |
| --- | --- | --- |
| Python runtime | [src/shar](src/shar/) | Tool calls, verification, recovery policy and memory |
| Local dashboard | [dashboard](dashboard/) | Inspect the Python agent, replay faults and run 64 benchmark cases |
| Web workspace | [web](web/) | Run built-in tools, edit workflows, compare recovery policies and optionally use Gemini |

### From a Git clone

Install Python 3.11 or newer and Node.js 24. From the repository root, build the local dashboard once before launching it.

```powershell
npm --prefix dashboard/frontend ci
npm --prefix dashboard/frontend run build
python launch.py --open
```

To run the web workspace independently, see the [web setup](web/README.md). The two dashboards have separate launch commands and use different runtimes.

### From the offline ZIP

Extract the complete release folder. On Windows with Python 3.11 or newer on PATH, double-click **Start-SHAR.cmd**. The included React build works offline without Node, pip packages or an API key. Keep the terminal open. Press Ctrl+C there to stop.

From a terminal in the project root, the equivalent command is

```powershell
python launch.py --open
```

Use [127.0.0.1:8000](http://127.0.0.1:8000/) if the browser does not open. If another program uses that port, run `python launch.py --open --port 8100`. In a source checkout, build the frontend first using the steps below.

## Three ways to explore

| View | What to try | What to check |
| --- | --- | --- |
| Recovery lab | Select a scenario and click Run scenario | Click an attempt for diagnosis, policy, output and configuration. Filter the logs or export the complete trace. |
| Agent | Choose Scripted and click Run agent | A single permissioned tool call takes two attempts. A separate goal verifier checks the final answer against a verified read. |
| Benchmarks | Click Run benchmark | Compare the results of 64 local workflow runs and export the full JSON report. |

The lab runs one offline example on initial connection and reconnect. All 17 scenarios inject controlled inputs into the actual runtime. Changing the scenario or adaptive setting clears the previous trace. Live requests require a separate opt-in.

Select **Delayed recovery → Compare policies**. The single-attempt baseline stops immediately. The standard policy succeeds on attempt three. The adaptive guard escalates on attempt two. Select each result to inspect the corresponding decisions, logs and verification. Export comparison preserves all three traces in one JSON file. The theme switch in the top bar remembers your preference on this device.

The [web workspace](web/) runs built-in tasks and workflows on the device after loading. Model discovery and approved Gemini tasks use the web server. Loading a model list alone does not confirm generation. Select **Test reply** to check a model with one potentially billable request. Avoid including secrets in tasks.

See the [presentation guide](docs/DEMO.md) for a three-minute walkthrough, interview questions and a résumé bullet.

## Architecture

```mermaid
flowchart TD
    UI["Local dashboard"] --> API["Loopback API"]
    API --> Agent["Bounded agent"]
    Agent --> Planner["Scripted planner or Gemini"]
    Agent --> Bridge["Typed tool and permission checks"]
    Bridge --> Runtime["Recovery orchestrator"]
    API --> Runtime
    Runtime --> Runner["Execute task"]
    Runner -->|Failure| Diagnose["Classify and diagnose"]
    Diagnose --> Policy{"Recovery policy"}
    Policy -->|Allowed| Guard{"Adaptive guard enabled and failure repeated?"}
    Guard -->|No| Retry["Wait and retry"]
    Retry --> Runner
    Guard -->|Yes| End["Escalate or stop"]
    Policy -->|Configured and safe| Backup["One fallback"]
    Backup --> Runner
    Policy -->|Blocked| End
    Runner -->|Success| Verify["Verify output"]
    Verify --> Result["Return trace"]
    End --> Result
    Result -.-> Memory["Observational memory"]
```

The Python core uses the standard library. The runtime limits retries using failure type, idempotency, timeout safety, retry count and elapsed budget. A fallback failure escalates. A timed-out Python thread may still finish later. Only mark timeout retries safe when overlapping execution is acceptable.

**Adaptive guard** is an optional rule in `RecoveryOrchestrator(adaptive=True)`. It can veto an otherwise allowed retry after two consecutive failures with matching root cause, failure type and exception class. It cannot grant permission or add retries. It uses only this execution's attempts. RecoveryMemory remains observational. There is no training or cross-run learning.

## Measured offline results

The benchmark runs 16 synthetic workloads per configuration with a simulated clock for delays. The following counts are from this release. Comparing these percentages directly with the earlier 11-workload suite would mix different inputs.

| Configuration | Execution successes | Verified successes | Attempts |
| --- | ---: | ---: | ---: |
| A · Single attempt | 5/16 | 2/16 | 16 |
| B · Standard SHAR | 9/16 | 5/16 | 27 |
| C · SHAR with memory | 9/16 | 5/16 | 27 |
| D · Adaptive guard | 8/16 | 4/16 | 23 |

Standard recovery restored execution in 4 of 11 initially failed workflows. One restored workflow produced stale backup data and failed verification. Memory recorded eight entries and preserved the standard outcomes. The guard saved four attempts overall and lost one verified recovery because the service returned on attempt three. Use standard recovery by default. These are controlled regression cases, so the rates do not estimate production reliability.

## Development and verification

Python 3.11+ is required. The frontend was built with Node 24. The following Windows commands start in the repository root. On Linux or macOS, activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
python benchmarks/run_benchmark.py
npm --prefix dashboard/frontend ci
npm --prefix dashboard/frontend run build
python launch.py --open
```

The benchmark writes `benchmarks/results/benchmark_results.json`. For hot reload, run `python launch.py` and, in a second terminal, `npm --prefix dashboard/frontend run dev`. Open [127.0.0.1:5173](http://127.0.0.1:5173/). The development proxy expects backend port 8000.

Run the browser tests after building the frontend. They start a separate local server on port 8128. Installing the browser requires a download unless CHROMIUM_PATH already points to a compatible executable.

```powershell
cd dashboard/frontend
npx playwright install chromium
npm test
```

The local dashboard and runtime passed 514 Python tests and 9 Chromium tests on Linux. The separate web suite includes 109 tests. Provider checks use simulated responses. The checked-in source excludes build output. The portable ZIP includes it.

## Optional Gemini mode

Use an API key and a model identifier available to your own account that supports function calls. Stop the offline server first. The following PowerShell commands keep the key out of source and shell history.

```powershell
$env:GEMINI_MODEL = Read-Host "Gemini model ID"
$secret = Read-Host "Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
try {
    python launch.py --enable-gemini --open
} finally {
    Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
    Remove-Variable secret -ErrorAction SilentlyContinue
}
```

Select **Agent → Gemini → Run Gemini** and confirm. The planner sends the fixed demo goal, tool declaration and follow-up tool results to Google. Charges and quotas may apply. The backend allows at most three planning steps and one read-only inventory tool call per run. Offline tests exercise the Gemini adapter with a simulated transport. No live provider call was made during this release check.

Use only on a trusted local machine. This is a loopback demo with no multi-user authentication. Do not expose it through a public tunnel. The model cannot select arbitrary programs or submit custom task definitions. The runtime cannot guarantee that a developer's idempotency declaration is correct.

See [engineering notes](docs/DEVELOPMENT_HANDOVER.md) for the API and recovery boundaries. The original project is an individual portfolio project. Third-party notices for bundled UI assets are in [THIRD_PARTY.txt](THIRD_PARTY.txt).
