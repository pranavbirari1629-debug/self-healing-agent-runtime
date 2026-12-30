import {
  ArrowRight,
  CheckCircle2,
  Clock,
  GitBranch,
  Layers,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type { ScenarioRunResponse } from "../types";

interface RecoveryTimelineProps {
  runResult: ScenarioRunResponse | null;
  selectedAttemptNumber: number | null;
  onSelectAttempt: (attemptNumber: number) => void;
}

export function RecoveryTimeline({
  runResult,
  selectedAttemptNumber,
  onSelectAttempt,
}: RecoveryTimelineProps) {
  const recovery = runResult?.recovery_result ?? null;

  return (
    <section className="panel" aria-labelledby="timeline-heading">
      <div className="panel__header">
        <div className="panel__title-group">
          <GitBranch size={17} className="panel__title-icon" />
          <h2 id="timeline-heading" className="panel__title">
            Recovery Timeline
          </h2>
        </div>
        {recovery && (
          <span className="panel__subtitle">
            {recovery.attempts.length} execution attempt
            {recovery.attempts.length === 1 ? "" : "s"} recorded · click an attempt to inspect
          </span>
        )}
      </div>

      <div className="panel__body">
        {!recovery ? (
          <div className="empty-state">
            <Layers size={22} />
            <div>
              <p className="empty-state__title">No execution timeline yet</p>
              <p className="empty-state__desc">
                Run a scenario above to inspect each TaskRunner attempt, failure diagnosis,
                RecoveryPolicy decision, and terminal outcome.
              </p>
            </div>
          </div>
        ) : (
          <div className="timeline">
            {recovery.attempts.map((attempt) => {
              const isSelected = attempt.attempt_number === selectedAttemptNumber;
              const isSuccess = attempt.task_result.is_success;

              return (
                <button
                  key={attempt.attempt_number}
                  type="button"
                  onClick={() => onSelectAttempt(attempt.attempt_number)}
                  className={`timeline-item ${isSelected ? "timeline-item--selected" : ""}`}
                >
                  <div className="timeline-item__rail" aria-hidden="true">
                    <span
                      className={`timeline-node ${
                        isSuccess ? "timeline-node--success" : "timeline-node--danger"
                      }`}
                    >
                      {isSuccess ? <CheckCircle2 size={14} /> : <XCircle size={14} />}
                    </span>
                    <span className="timeline-connector" />
                  </div>

                  <div className="timeline-item__content">
                    <div className="timeline-item__top">
                      <div className="timeline-item__title-row">
                        <span className="timeline-item__attempt">
                          Attempt #{attempt.attempt_number}
                        </span>
                        <span
                          className={`badge ${
                            isSuccess ? "badge--success" : "badge--danger"
                          }`}
                        >
                          {attempt.task_result.outcome.toUpperCase()}
                        </span>
                        <code className="mono-chip">{attempt.task_name}</code>
                      </div>
                      <span className="timeline-item__timing">
                        <Clock size={13} />
                        {attempt.elapsed_ms.toFixed(2)} ms
                      </span>
                    </div>

                    {!isSuccess && attempt.task_result.exception_type && (
                      <div className="timeline-item__error">
                        <code>{attempt.task_result.exception_type}:</code>{" "}
                        <span>{attempt.task_result.exception_message ?? "No message"}</span>
                      </div>
                    )}

                    {isSuccess && attempt.task_result.output !== null && (
                      <div className="timeline-item__output">
                        <span>Returned output:</span>
                        <code>{JSON.stringify(attempt.task_result.output)}</code>
                      </div>
                    )}

                    <div className="timeline-item__stages">
                      {attempt.classification ? (
                        <span className="stage-pill stage-pill--warn">
                          Classified: {attempt.classification.category} (
                          {attempt.classification.failure_type})
                        </span>
                      ) : (
                        <span className="stage-pill stage-pill--neutral">
                          No failure classification
                        </span>
                      )}

                      {attempt.diagnosis && (
                        <span className="stage-pill stage-pill--info">
                          Diagnosis: {attempt.diagnosis.root_cause} (
                          {attempt.diagnosis.confidence})
                        </span>
                      )}

                      {attempt.decision && (
                        <span className="stage-pill stage-pill--accent">
                          <ArrowRight size={12} />
                          Policy: {attempt.decision.action}
                          {attempt.decision.delay_seconds > 0
                            ? ` after ${attempt.decision.delay_seconds.toFixed(3)}s`
                            : ""}
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}

            <div className="timeline-terminal">
              <div className="timeline-item__rail" aria-hidden="true">
                <span
                  className={`timeline-node ${
                    recovery.is_success ? "timeline-node--success" : "timeline-node--danger"
                  }`}
                >
                  <ShieldCheck size={14} />
                </span>
              </div>
              <div className="timeline-terminal__card">
                <div className="timeline-terminal__row">
                  <span className="timeline-terminal__label">Terminal Orchestrator Outcome</span>
                  <span
                    className={`badge ${
                      recovery.is_success ? "badge--success" : "badge--danger"
                    }`}
                  >
                    {recovery.status.toUpperCase()}
                  </span>
                  {recovery.verification && (
                    <span
                      className={`badge ${
                        recovery.is_verified ? "badge--success" : "badge--warning"
                      }`}
                    >
                      Verification: {recovery.verification.status.toUpperCase()}
                    </span>
                  )}
                </div>
                <p className="timeline-terminal__meta">
                  Completed in {recovery.total_attempts} attempt
                  {recovery.total_attempts === 1 ? "" : "s"} ·{" "}
                  {recovery.total_elapsed_ms.toFixed(2)} ms total
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
