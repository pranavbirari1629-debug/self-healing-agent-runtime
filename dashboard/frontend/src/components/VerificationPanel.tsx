import { FileCode2, ShieldAlert, ShieldCheck } from "lucide-react";
import type { ScenarioRunResponse } from "../types";

interface VerificationPanelProps {
  runResult: ScenarioRunResponse | null;
}

export function VerificationPanel({ runResult }: VerificationPanelProps) {
  const recovery = runResult?.recovery_result ?? null;
  const verification = recovery?.verification ?? null;
  const finalResult = recovery?.final_result ?? null;

  return (
    <section className="panel" aria-labelledby="verification-heading">
      <div className="panel__header">
        <div className="panel__title-group">
          {recovery?.is_verified ? (
            <ShieldCheck size={17} className="panel__title-icon" />
          ) : (
            <ShieldAlert size={17} className="panel__title-icon" />
          )}
          <h2 id="verification-heading" className="panel__title">
            Output Verification &amp; Final Result
          </h2>
        </div>

        {verification && (
          <span
            className={`badge ${
              verification.is_verified ? "badge--success" : "badge--danger"
            }`}
          >
            {verification.status.toUpperCase()}
          </span>
        )}
      </div>

      <div className="panel__body">
        {!recovery || !finalResult ? (
          <div className="empty-state">
            <FileCode2 size={22} />
            <div>
              <p className="empty-state__title">No verified output yet</p>
              <p className="empty-state__desc">
                SHAR invokes the configured OutputVerifier after execution succeeds and reports
                the verification verdict alongside the final TaskResult payload.
              </p>
            </div>
          </div>
        ) : (
          <div className="verification-stack">
            <div className="kv-grid">
              <div className="kv-item">
                <span className="kv-item__label">Verification Verdict</span>
                <span
                  className={`kv-item__value ${
                    recovery.is_verified ? "text-success" : "text-danger"
                  }`}
                >
                  {verification ? verification.status : "No verifier attached"} (is_verified=
                  {String(recovery.is_verified)})
                </span>
              </div>

              <div className="kv-item">
                <span className="kv-item__label">Verifier Name</span>
                <code className="kv-item__value">
                  {verification ? verification.verifier_name : "—"}
                </code>
              </div>

              <div className="kv-item kv-item--full">
                <span className="kv-item__label">Verifier Reason</span>
                <span className="kv-item__value">
                  {verification?.reason || "No reason string recorded"}
                </span>
              </div>

              {verification?.error && (
                <div className="kv-item kv-item--full">
                  <span className="kv-item__label">Verifier Error</span>
                  <code className="kv-item__value text-danger">{verification.error}</code>
                </div>
              )}
            </div>

            <div className="output-block">
              <div className="output-block__header">
                <span>Final TaskResult Output</span>
                <span className="output-block__meta">
                  outcome={finalResult.outcome} · {finalResult.execution_time_ms.toFixed(2)} ms
                </span>
              </div>
              <pre className="json-pre">
                {JSON.stringify(
                  {
                    task_name: finalResult.task_name,
                    outcome: finalResult.outcome,
                    is_success: finalResult.is_success,
                    output: finalResult.output,
                    failure_type: finalResult.failure_type,
                    correlation_id: finalResult.correlation_id,
                  },
                  null,
                  2
                )}
              </pre>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
