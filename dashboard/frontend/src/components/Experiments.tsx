import { useState } from "react";
import { Bot, Download, Play } from "lucide-react";
import { evaluate } from "../api";
import type { AgentRun, Benchmark } from "../types";
import { Trace, ExportButton, human } from "./Trace";

function useRun<T>(path: string) {
  const [result, set] = useState<T>();
  const [error, fail] = useState("");
  const [busy, wait] = useState(false);
  function reset() {
    set(undefined);
    fail("");
  }
  async function start(planner?: string) {
    reset();
    wait(true);
    try {
      set(await evaluate<T>(path, planner));
    } catch (e) {
      fail(e instanceof Error ? e.message : "Request failed");
    } finally {
      wait(false);
    }
  }
  return { result, error, busy, start, reset };
}

export function AgentView({ live }: { live: boolean }) {
  const [mode, choose] = useState("scripted");
  const { result: r, error, busy, start, reset } = useRun<AgentRun>("agent");
  return (
    <div className="stack">
      <section className="card controls">
        <div className="line">
          <div>
            <h2>Read the inventory count for batch 7</h2>
            <p>
              The first read loses its connection. The agent must use the
              verified tool result and report the exact count.
            </p>
          </div>
          <button
            className="primary"
            disabled={busy || (mode === "gemini" && !live)}
            onClick={() => {
              if (
                mode === "scripted" ||
                window.confirm(
                  "Send the demo goal, tool schema and results to Gemini? Model usage may cost money.",
                )
              )
                start(mode);
            }}
          >
            <Bot size={18} />
            {busy
              ? "Planning…"
              : mode === "gemini"
                ? "Run Gemini"
                : "Run agent"}
          </button>
        </div>
        <div className="options">
          <select
            aria-label="Planner"
            disabled={busy}
            value={mode}
            onChange={(e) => {
              choose(e.target.value);
              reset();
            }}
          >
            <option value="scripted">Scripted · offline</option>
            <option value="gemini" disabled={!live}>
              Gemini · live
            </option>
          </select>
          <span>
            3 steps maximum · 1 read-only tool call · 1 permitted retry
          </span>
        </div>
        {!live && (
          <details>
            <summary>Enable live Gemini planning</summary>
            <p>
              Set GEMINI_API_KEY and GEMINI_MODEL in the server environment,
              then launch with --enable-gemini. See the README for local setup.
              Live runs send this demo to Google and may incur charges.
            </p>
          </details>
        )}
      </section>
      {error && (
        <div className="card notice bad" role="alert">
          {error}
        </div>
      )}
      {r && (
        <>
          <section className="card detail">
            <div className="heading">
              <h2>
                {r.planner} · {human(r.status)}
              </h2>
              <ExportButton data={r} name="agent-run">
                <Download size={15} />
                Export run
              </ExportButton>
            </div>
            <p>{r.goal}</p>
            <div className="metrics">
              <div>
                <small>Goal verification</small>
                <strong className={r.verified ? "good" : "bad"}>
                  {r.verified ? "Verified" : "Not verified"}
                </strong>
              </div>
              <div>
                <small>Steps</small>
                <strong>{r.steps.length}</strong>
              </div>
              <div>
                <small>Tool calls</small>
                <strong>{r.tool_calls}</strong>
              </div>
              <div>
                <small>Elapsed</small>
                <strong>{r.elapsed_ms} ms</strong>
              </div>
            </div>
            {r.steps.map((s, i) => (
              <p key={i}>
                {i + 1}. {human(s.action)}{" "}
                {s.tool && (
                  <code>
                    {s.tool} · {s.status}
                  </code>
                )}
              </p>
            ))}
            <pre>{r.error || r.output || "No answer returned"}</pre>
          </section>
          {r.steps.map(
            (s, i) => s.recovery && <Trace key={i} result={s.recovery} />,
          )}
        </>
      )}
    </div>
  );
}

const names = [
  "Single attempt",
  "Self-healing",
  "With memory",
  "Adaptive guard",
];
export function Benchmarks() {
  const { result: r, error, busy, start } = useRun<Benchmark>("benchmark");
  const rows = Object.values(r?.baselines ?? {});
  const n = r?.benchmark_metadata.scenario_count ?? 0;
  return (
    <div className="stack">
      <section className="card controls">
        <div className="line">
          <div>
            <h2>Compare four runtime configurations</h2>
            <p>
              Run the same 16 synthetic workloads under each configuration. A
              simulated clock controls backoff. Counts reflect local executions.
            </p>
          </div>
          <button className="primary" disabled={busy} onClick={() => start()}>
            <Play size={16} />
            {busy ? "Evaluating…" : "Run benchmark"}
          </button>
        </div>
      </section>
      {error && (
        <div role="alert" className="card notice bad">
          {error}
        </div>
      )}
      {r && (
        <>
          <section className="card detail">
            <div className="heading">
              <h2>Verified outcomes</h2>
              <ExportButton name="shar-benchmark" data={r}>
                <Download size={16} />
                Export JSON
              </ExportButton>
            </div>
            {rows.map(({ metrics: m }, i) => (
              <div className="bar" key={i}>
                <b>{names[i]}</b>
                <progress value={m.verified_success_count} max={n} />
                <code>
                  {m.verified_success_count}/{n} verified
                </code>
                <span>
                  {m.execution_success_count} executed successfully ·{" "}
                  {m.total_execution_attempts} attempts
                </span>
              </div>
            ))}
            <p>
              Memory recorded {rows[2].metrics.memory_entries_recorded} entries.{" "}
              {r.comparison_summary.b_and_c_identical_execution &&
              r.comparison_summary.b_and_c_identical_verification
                ? "All execution and verification outcomes matched standard recovery."
                : "A difference was detected."}
            </p>
            <p>
              The adaptive guard can save attempts during outages. Check late
              recovery below to see when it stops too soon.
            </p>
          </section>
          <section className="card detail">
            <h2>Workflow breakdown</h2>
            <p>
              Each cell shows the verification or execution outcome and number
              of attempts. Hover for the runtime status.
            </p>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Workload</th>
                    {names.map((name) => (
                      <th key={name}>{name}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {r.scenarios.map((s, i) => (
                    <tr key={s.name}>
                      <th title={s.description}>{human(s.name)}</th>
                      {rows.map((b, j) => {
                        const w = b.workflow_details[i];
                        return (
                          <td
                            key={j}
                            title={
                              human(w.status) +
                              " · Verification " +
                              (w.verification_status ?? "unavailable")
                            }
                            className={
                              w.is_verified
                                ? "good"
                                : w.is_success
                                  ? "warn"
                                  : ""
                            }
                          >
                            {w.is_verified
                              ? "Verified"
                              : w.is_success
                                ? w.verification_status === "failed"
                                  ? "Rejected"
                                  : human(w.verification_status ?? "Unverified")
                                : "Failed"}{" "}
                            · {w.attempts}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
