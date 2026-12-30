import { Activity, ShieldAlert, Sparkles, Timer } from "lucide-react";
import type { AttemptRecordData, ScenarioRunResponse } from "../types";

interface FailureDiagnosisPolicyProps {
  runResult: ScenarioRunResponse | null;
  selectedAttemptNumber: number | null;
  onSelectAttempt: (attemptNumber: number) => void;
}

function findPrimaryDiagnosticAttempt(
  attempts: AttemptRecordData[],
  selectedAttemptNumber: number | null
): AttemptRecordData | null {
  if (attempts.length === 0) {
    return null;
  }
  if (selectedAttemptNumber !== null) {
    const match = attempts.find((a) => a.attempt_number === selectedAttemptNumber);
    if (match) {
      return match;
    }
  }
  return (
    attempts.find((a) => a.diagnosis !== null || a.decision !== null) ?? attempts[0]
  );
}

export function FailureDiagnosisPolicy({
  runResult,
  selectedAttemptNumber,
  onSelectAttempt,
}: FailureDiagnosisPolicyProps) {
  const recovery = runResult?.recovery_result ?? null;
  const attempts = recovery?.attempts ?? [];
  const inspectedAttempt = findPrimaryDiagnosticAttempt(
    attempts,
    selectedAttemptNumber
  );

  const firstFailedAttempt = attempts.find(
    (a) => a.classification !== null || a.diagnosis !== null
  );

  const classification = inspectedAttempt?.classification ?? null;
  const diagnosis = inspectedAttempt?.diagnosis ?? null;
  const decision = inspectedAttempt?.decision ?? null;

  return (
    <section className="panel" aria-labelledby="diagnosis-policy-heading">
      <div className="panel__header">
        <div className="panel__title-group">
          <ShieldAlert size={17} className="panel__title-icon" />
          <h2 id="diagnosis-policy-heading" className="panel__title">
            Failure, Diagnosis &amp; Recovery Policy
          </h2>
        </div>

        {attempts.length > 0 && inspectedAttempt && (
          <div className="attempt-tabs" role="tablist" aria-label="Inspect attempt">
            {attempts.map((attempt) => {
              const active = attempt.attempt_number === inspectedAttempt.attempt_number;
              return (
                <button
                  key={attempt.attempt_number}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => onSelectAttempt(attempt.attempt_number)}
                  className={`attempt-tab ${active ? "attempt-tab--active" : ""}`}
                >
                  Attempt #{attempt.attempt_number}
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div className="panel__body">
        {!recovery || !inspectedAttempt ? (
          <div className="empty-state">
            <Activity size={22} />
            <div>
              <p className="empty-state__title">No failure or policy data yet</p>
              <p className="empty-state__desc">
                Once a scenario executes, this panel shows FailureDetector classification,
                DiagnosisEngine root cause analysis, and RecoveryPolicy gating decisions.
              </p>
            </div>
          </div>
        ) : !classification && !diagnosis && !decision ? (
          <div className="empty-state empty-state--compact">
            <Sparkles size={18} />
            <div>
              <p className="empty-state__title">
                Attempt #{inspectedAttempt.attempt_number} succeeded cleanly
              </p>
              <p className="empty-state__desc">
                No failure classification, diagnosis, or recovery action was triggered on this
                attempt.
              </p>
              {firstFailedAttempt && (
                <button
                  type="button"
                  className="btn-link"
                  onClick={() => onSelectAttempt(firstFailedAttempt.attempt_number)}
                >
                  Inspect failure &amp; policy on Attempt #{firstFailedAttempt.attempt_number}
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="split-grid">
            <div className="subpanel">
              <div className="subpanel__header">
                <h3>Failure Classification &amp; Diagnosis</h3>
                {classification && (
                  <span
                    className={`badge ${
                      classification.is_retryable ? "badge--warning" : "badge--danger"
                    }`}
                  >
                    {classification.category.toUpperCase()}
                  </span>
                )}
              </div>

              {classification && (
                <div className="kv-grid">
                  <div className="kv-item">
                    <span className="kv-item__label">Failure Type</span>
                    <code className="kv-item__value">{classification.failure_type}</code>
                  </div>
                  <div className="kv-item">
                    <span className="kv-item__label">Retryable Classification</span>
                    <span className="kv-item__value">
                      {classification.is_retryable ? "Yes (retryable)" : "No (non-retryable)"}
                    </span>
                  </div>
                  <div className="kv-item">
                    <span className="kv-item__label">Exception</span>
                    <code className="kv-item__value">
                      {classification.context.exception_type ?? "None"}
                    </code>
                  </div>
                  <div className="kv-item">
                    <span className="kv-item__label">Exec Time</span>
                    <span className="kv-item__value">
                      {classification.context.execution_time_ms.toFixed(2)} ms
                    </span>
                  </div>
                </div>
              )}

              {diagnosis && (
                <div className="diagnosis-box">
                  <div className="diagnosis-box__top">
                    <div>
                      <span className="kv-item__label">Root Cause</span>
                      <div className="diagnosis-box__cause">{diagnosis.root_cause}</div>
                    </div>
                    <span className="badge badge--info">
                      Confidence: {diagnosis.confidence}
                    </span>
                  </div>
                  <p className="diagnosis-box__desc">{diagnosis.description}</p>

                  {diagnosis.context.exception_message && (
                    <div className="code-snippet">
                      <span className="kv-item__label">Captured Exception Message</span>
                      <code>{diagnosis.context.exception_message}</code>
                    </div>
                  )}

                  {diagnosis.missing_info.length > 0 && (
                    <div className="missing-info">
                      <span className="kv-item__label">Diagnostic Missing Info</span>
                      <ul>
                        {diagnosis.missing_info.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="subpanel">
              <div className="subpanel__header">
                <h3>RecoveryPolicy Decision</h3>
                {decision && (
                  <span className="badge badge--accent">
                    Action: {decision.action.toUpperCase()}
                  </span>
                )}
              </div>

              {decision ? (
                <>
                  <p className="policy-reason">{decision.reason}</p>

                  <div className="kv-grid">
                    <div className="kv-item">
                      <span className="kv-item__label">Safe to Retry</span>
                      <span
                        className={`kv-item__value ${
                          decision.is_safe_to_retry ? "text-success" : "text-danger"
                        }`}
                      >
                        {decision.is_safe_to_retry ? "True (safety checks passed)" : "False"}
                      </span>
                    </div>
                    <div className="kv-item">
                      <span className="kv-item__label">Scheduled Backoff Delay</span>
                      <span className="kv-item__value kv-item__value--inline">
                        <Timer size={13} />
                        {decision.delay_seconds.toFixed(4)} s
                      </span>
                    </div>
                    <div className="kv-item">
                      <span className="kv-item__label">Budget Exhausted</span>
                      <span className="kv-item__value">
                        {String(decision.budget_exhausted)}
                      </span>
                    </div>
                    <div className="kv-item">
                      <span className="kv-item__label">Backoff Exceeds Budget</span>
                      <span className="kv-item__value">
                        {String(decision.backoff_exceeded_budget)}
                      </span>
                    </div>
                    {decision.suggested_task_name && (
                      <div className="kv-item kv-item--full">
                        <span className="kv-item__label">Suggested Fallback Task</span>
                        <code className="kv-item__value">{decision.suggested_task_name}</code>
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <p className="empty-state__desc">No policy decision recorded on this attempt.</p>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
