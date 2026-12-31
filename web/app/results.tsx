"use client";
import { useState, type ReactNode } from "react";
import {
  Check,
  CircleCheck,
  CircleAlert,
  Clipboard,
  Download,
  RotateCcw,
  ShieldCheck,
  Timer,
  Layers,
  Search,
  ChevronDown,
} from "lucide-react";
import type { Flow } from "../lib/shar/workflows";
import type { Trace } from "../lib/shar/runtime";
import type { Report } from "../lib/shar/scenarios";
export type Run = Trace & {
  task: string;
  expected?: string;
  originalStatus?: string;
  localDemo?: boolean;
  onDevice?: boolean;
  filename?: string;
  steps?: Trace[];
  flow?: Flow;
  mode?: "auto" | "tools" | "gemini";
};
// Normalize the old display of provider failures without inventing an HTTP
// status. Older exports retain the original policy status for auditing.
export function restoreRun(r: Run): Run {
  if (
    !r.name.startsWith("gemini-") ||
    !["failed_non_idempotent", "failed_timeout_unsafe"].includes(r.status)
  )
    return r;
  const last = r.attempts.at(-1);
  const issue =
    r.status === "failed_timeout_unsafe"
      ? "timeout"
      : last?.error?.includes("quota or rate")
        ? "rate_limit"
        : last?.error?.includes("temporarily unavailable")
          ? "unavailable"
          : "network";
  const reason =
    "SHAR stopped after this request to avoid another possible charge.";
  return {
    ...r,
    originalStatus: r.status,
    status: "failed_provider_" + issue,
    reason,
    attempts: r.attempts.map((a) => ({ ...a, reason })),
  };
}
const labels: Record<string, string> = {
  failed_provider_unavailable: "Gemini unavailable",
  failed_provider_rate_limit: "Gemini rate limit",
  failed_provider_access: "Gemini access denied",
  failed_provider_model: "Model unavailable",
  failed_provider_request: "Gemini request declined",
  failed_provider_timeout: "Gemini timeout",
  failed_provider_cancelled: "Cancelled",
  failed_provider_network: "Connection interrupted",
  failed_provider_response: "Incomplete answer",
  failed_non_idempotent: "Blocked duplicate action",
  failed_timeout_unsafe: "Blocked after timeout",
  failed_permanent: "Stopped on permanent error",
  failed_unknown: "Unclassified failure",
  failed_retries_exhausted: "Retry limit reached",
  failed_budget_exceeded: "Recovery budget exhausted",
  failed_without_recovery: "Stopped after one attempt",
  failed_workflow: "Workflow stopped",
  succeeded_first_attempt: "Completed on first attempt",
};
export const nice = (s: string) =>
  labels[s] ?? s.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
export const successful = (s: string) => /^(succeeded|recovered)/.test(s);
export function download(
  name: string,
  text: string,
  type = "application/json",
) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
export function Result({
  r,
  reuse,
  providerControls,
}: {
  r: Run;
  reuse?: () => void;
  providerControls?: ReactNode;
}) {
  const providerFailure = r.status.startsWith("failed_provider_");
  const [copied, copy] = useState(false);
  const [filter, setFilter] = useState("");
  const ok = successful(r.status);
  const approved = r.verdict === "verified";
  const validated =
    ok && r.verdict !== "failed" && r.verdict !== "inconclusive";
  const excerpt = r.task.length > 260 ? r.task.slice(0, 260) + "…" : r.task;
  const json = ["JSON formatter", "CSV to JSON"].includes(
    r.flow ? (r.steps?.at(-1)?.name ?? "") : r.name,
  );
  return (
    <div className="stack">
      <div className="line wrap">
        <div className="chips">
          <span className={"tag " + (validated ? "teal" : "peach")}>
            {validated ? <CircleCheck /> : <CircleAlert />}
            {r.flow && r.status === "succeeded_first_attempt"
              ? "Workflow completed"
              : nice(r.status)}
          </span>
          {r.onDevice && !r.demo && (
            <span className="tag lilac">On device</span>
          )}
          {r.demo && (
            <span className="tag lilac">
              {r.localDemo ? "Local demo" : "Demo"}
            </span>
          )}
        </div>
        <button
          className="quiet"
          onClick={() =>
            download("shar-" + r.id + ".json", JSON.stringify(r, null, 2))
          }
        >
          <Download />
          Export trace
        </button>
      </div>
      <section className="box">
        <div className="line wrap">
          <h2>
            {r.demo && r.name === "Gemini outage"
              ? r.name
              : (r.answeredBy ?? r.name)}
          </h2>
          <span className="muted meta">
            {new Date(r.time).toLocaleString()}
          </span>
        </div>
        <div className="prompt">
          {excerpt}
          {r.filename && " · " + r.filename}
        </div>
        {r.answeredBy && (
          <p className="lilac">
            {r.demo ? (
              "The backup returned a sample answer. No request was sent to Gemini."
            ) : (
              <>
                The primary model {r.name} was unavailable. Your approved backup
                answered.
              </>
            )}
          </p>
        )}
        {r.answer && (
          <>
            <div className="line">
              <h3>Output</h3>
              <div className="chips">
                <button
                  className="quiet"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(r.answer);
                      copy(true);
                      setTimeout(() => copy(false), 1800);
                    } catch {
                      download("output.txt", r.answer, "text/plain");
                    }
                  }}
                >
                  {copied ? <Check /> : <Clipboard />}
                  {copied ? "Copied" : "Copy"}
                </button>
                <button
                  className="icon"
                  aria-label="Download output"
                  title="Download output"
                  onClick={() =>
                    download(
                      json ? "output.json" : "output.txt",
                      r.answer,
                      json ? "application/json" : "text/plain",
                    )
                  }
                >
                  <Download />
                </button>
              </div>
            </div>
            <pre>{r.answer}</pre>
          </>
        )}
        {r.expected && (
          <>
            <h3>Expected output</h3>
            <pre>{r.expected}</pre>
          </>
        )}
        {!ok && <p className="error">{r.attempts.at(-1)?.error}</p>}
        {providerFailure ? (
          <>
            <p>{r.reason}</p>
            {!r.demo && providerControls}
          </>
        ) : (
          <div
            className={
              "check " +
              (approved ? "teal" : r.verdict === "failed" ? "peach" : "lilac")
            }
          >
            {approved ? <ShieldCheck /> : <CircleAlert />}
            <div>
              <b>{ok ? nice(r.verdict) : "No output to verify"}</b>
              <p>{r.reason}</p>
              {ok && r.check && <small>{r.check}</small>}
            </div>
          </div>
        )}
        {r.flow && (
          <details>
            <summary>
              Workflow input
              <ChevronDown />
            </summary>
            <pre>{r.flow.input}</pre>
          </details>
        )}
        {r.steps?.map((step, i) => (
          <details key={step.id}>
            <summary>
              Tool call {i + 1} · {step.name} · {nice(step.verdict)}{" "}
              <ChevronDown />
            </summary>
            <p>
              {nice(step.status)} · {step.attempts.length}{" "}
              {step.attempts.length === 1 ? "attempt" : "attempts"} ·{" "}
              {step.elapsed} ms
            </p>
            <p>{step.reason}</p>
            <pre>{step.answer || step.attempts.at(-1)?.error}</pre>
          </details>
        ))}
        {reuse && !r.flow && (
          <button className="quiet reuse" onClick={reuse}>
            <RotateCcw />
            Edit task
          </button>
        )}
      </section>
      <section className="box">
        <div className="line wrap">
          <h2>Execution trace</h2>
          <span className="meta chips">
            <Layers />
            {r.attempts.length}{" "}
            {r.attempts.length === 1 ? "attempt" : "attempts"}
            <Timer />
            {r.elapsed >= 1000
              ? (r.elapsed / 1000).toFixed(1) + " s"
              : r.elapsed + " ms"}
          </span>
        </div>
        <p className="meta">
          {r.name.startsWith("gemini-")
            ? r.attempts.length > 1
              ? "Approved model fallback"
              : "Single model run"
            : (r.policy ?? (r.guard ? "Adaptive" : "Standard")) +
              " policy"}{" "}
          · {r.id.slice(0, 8)}
        </p>
        {r.attempts.map((a, i) => (
          <div key={i} className="event">
            <div className={"event-icon " + (a.error ? "peach" : "teal")}>
              {a.error ? <CircleAlert /> : <CircleCheck />}
            </div>
            <div>
              <div className="line wrap">
                <b>
                  Attempt {i + 1} · {a.action}
                  {a.wait > 0 ? " after " + a.wait + " ms" : ""}
                </b>
                <span className="meta">
                  {a.name} ·{" "}
                  {a.ms >= 1000
                    ? (a.ms / 1000).toFixed(1) + " s"
                    : a.ms + " ms"}
                </span>
              </div>
              {a.error && (
                <p className="error">
                  {nice(a.cause || "unknown")} · {a.error}
                </p>
              )}
              {a.reason !== r.reason && <p>{a.reason}</p>}
            </div>
          </div>
        ))}
        <details>
          <summary>
            Structured logs <ChevronDown />
          </summary>
          <label className="search">
            <Search />
            <input
              placeholder="Filter events"
              aria-label="Filter events"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            />
          </label>
          <pre>
            {r.attempts
              .map((a, i) => ({ run_id: r.id, attempt: i + 1, ...a }))
              .filter((a) =>
                JSON.stringify(a).toLowerCase().includes(filter.toLowerCase()),
              )
              .map((a) => JSON.stringify(a, null, 2))
              .join("\n") || "No matching events"}
          </pre>
        </details>
      </section>
    </div>
  );
}
export function Bench({ rows }: { rows: Report }) {
  return (
    <div className="stack">
      <section className="box">
        <div className="line wrap">
          <h2>Verified outcomes</h2>
          <button
            className="quiet"
            onClick={() =>
              download("SHAR-benchmark.json", JSON.stringify(rows, null, 2))
            }
          >
            <Download />
            Export JSON
          </button>
        </div>
        {rows.map((row, i) => (
          <div key={row.mode} className="bar">
            <b>{row.mode}</b>
            <span>
              <i
                style={{
                  width: (100 * row.verified) / row.runs.length + "%",
                  background: ["#87889b", "#a18bfa", "#64d8c8", "#ebac78"][i],
                }}
              />
            </span>
            <code>
              {row.verified}/{row.runs.length}
            </code>
            <small>
              {row.completed} completed · {row.attempts} attempts
            </small>
          </div>
        ))}
        <p>
          Memory recorded {rows[2].memory.length} observations. The adaptive
          guard used {rows[1].attempts - rows[3].attempts} fewer attempts and
          verified {rows[1].verified - rows[3].verified} fewer{" "}
          {rows[1].verified - rows[3].verified === 1 ? "workflow" : "workflows"}{" "}
          than standard recovery.
        </p>
      </section>
      <section className="box">
        <h2>Workload details</h2>
        <p>
          Each cell shows the verification verdict and attempt count. Select a
          verdict for the execution status.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Scenario</th>
                {rows.map((x) => (
                  <th key={x.mode}>{x.mode}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows[0].runs.map((x, i) => (
                <tr key={x.name}>
                  <th>{x.name}</th>
                  {rows.map(({ runs, mode }) => (
                    <td key={mode}>
                      <details>
                        <summary
                          className={
                            runs[i].verification === "verified"
                              ? "teal"
                              : successful(runs[i].status)
                                ? "lilac"
                                : "muted"
                          }
                        >
                          {nice(runs[i].verification)} · {runs[i].attempts}
                        </summary>
                        <small>{nice(runs[i].status)}</small>
                      </details>
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
