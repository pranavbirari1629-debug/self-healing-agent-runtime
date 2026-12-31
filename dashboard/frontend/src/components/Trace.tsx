import { useState, type ReactNode } from "react";
import {
  CircleCheck,
  CircleX,
  ArrowRight,
  RotateCcw,
  GitBranch,
  ShieldCheck,
  ShieldAlert,
  Timer,
  Layers,
  ScanLine,
} from "lucide-react";
import type { RecoveryResultData, TaskConfigSummary } from "../types";
export const human = (s: string) =>
  s.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
export function ExportButton({
  data,
  name,
  children,
}: {
  data: unknown;
  name: string;
  children: ReactNode;
}) {
  return (
    <button
      className="secondary"
      onClick={() => {
        const a = document.createElement("a");
        a.href = URL.createObjectURL(
          new Blob([JSON.stringify(data, null, 2)], {
            type: "application/json",
          }),
        );
        a.download = name + ".json";
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1000);
      }}
    >
      {children}
    </button>
  );
}

export function Trace({
  result: r,
  config,
}: {
  result: RecoveryResultData;
  config?: TaskConfigSummary;
}) {
  const [selected, select] = useState(0);
  const a = r.attempts[selected] ?? r.attempts[0],
    v = r.verification;
  const status = human(r.status)
    .replace("Succeeded first attempt", "First attempt")
    .replace("Recovered via ", "Recovered · ")
    .replace("Failed ", "Stopped · ");
  const verdict = v?.status ?? "unverified";
  return (
    <>
      <section className="card trace">
        <div className="heading">
          <h2>Execution trace</h2>
          <code>{r.correlation_id}</code>
        </div>
        <div className="metrics">
          <div>
            <small>
              <ScanLine />
              Execution
            </small>
            <strong className={r.is_success ? "good" : "bad"}>{status}</strong>
          </div>
          <div>
            <small>
              <Layers />
              Attempts
            </small>
            <strong>{r.total_attempts}</strong>
          </div>
          <div>
            <small>
              <Timer />
              Elapsed
            </small>
            <strong>{r.total_elapsed_ms.toFixed(1)} ms</strong>
          </div>
          <div>
            <small>
              <ShieldCheck />
              Verification
            </small>
            <strong className={r.is_verified ? "good" : "bad"}>
              {human(verdict)}
            </strong>
          </div>
        </div>
        <div className="path">
          {r.attempts.map((step, i) => {
            const ok = step.task_result.is_success,
              Icon = ok ? CircleCheck : CircleX;
            const d = step.decision;
            const Action = d?.action === "fallback" ? GitBranch : RotateCcw;
            return (
              <div className="segment" key={i}>
                <button
                  className={"node " + (ok ? "pass" : "fail")}
                  aria-pressed={selected === i}
                  onClick={() => select(i)}
                >
                  <Icon />
                  <span>
                    Attempt {i + 1}
                    <b>{ok ? "Success" : "Failed"}</b>
                  </span>
                </button>
                {i < r.attempts.length - 1 && d && (
                  <div className="link">
                    <Action size={15} />
                    {human(d.action)}
                    {d.delay_seconds > 0
                      ? " · " + Math.round(d.delay_seconds * 1000) + " ms"
                      : ""}
                  </div>
                )}
              </div>
            );
          })}
          <ArrowRight size={18} />
          <div className={"node " + (r.is_verified ? "pass" : "fail")}>
            {r.is_verified ? <ShieldCheck /> : <ShieldAlert />}
            <span>
              Output<b>{human(verdict)}</b>
            </span>
          </div>
        </div>
        <div className="verdict">{v?.reason || "No verification result"}</div>
      </section>
      <section className="card detail">
        <div className="heading">
          <h2>Attempt {a.attempt_number}</h2>
          <code>
            {a.task_name} · {a.elapsed_ms.toFixed(2)} ms
          </code>
        </div>
        {a.task_result.is_success ? (
          <>
            <small>RETURNED OUTPUT</small>
            <pre>{JSON.stringify(a.task_result.output, null, 2)}</pre>
          </>
        ) : (
          <>
            <p className="exception">
              <b>
                {a.task_result.exception_type || a.task_result.failure_type}
              </b>{" "}
              {a.task_result.exception_message}
            </p>
            <div className="pair">
              <div>
                <small>DIAGNOSIS</small>
                <h3>{human(a.diagnosis?.root_cause ?? "Unknown")}</h3>
                <p>
                  {human(a.classification?.category ?? "unknown")} ·{" "}
                  {a.diagnosis?.confidence} confidence
                </p>
                <p>{a.diagnosis?.description}</p>
              </div>
              <div>
                <small>POLICY DECISION</small>
                <h3>
                  {human(a.decision?.action ?? "none")}
                  {a.decision?.suggested_task_name &&
                    " → " + a.decision.suggested_task_name}
                </h3>
                <p>{a.decision?.reason}</p>
              </div>
            </div>
          </>
        )}
        <details>
          <summary>Inspect decision, verification and task settings</summary>
          <pre>
            {JSON.stringify(
              { attempt: a, verification: v, settings: config },
              null,
              2,
            )}
          </pre>
        </details>
      </section>
    </>
  );
}
