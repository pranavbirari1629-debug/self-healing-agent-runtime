import {
  Activity,
  CheckCircle2,
  Clock,
  GitBranch,
  Server,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import type { HealthResponse, ScenarioRunResponse } from "../types";

interface OverviewCardsProps {
  health: HealthResponse | null;
  healthError: string | null;
  healthLoading: boolean;
  runResult: ScenarioRunResponse | null;
  isRunning: boolean;
}

function formatDurationMs(ms: number): string {
  if (ms < 1000) {
    return `${ms.toFixed(1)} ms`;
  }
  return `${(ms / 1000).toFixed(2)} s`;
}

export function OverviewCards({
  health,
  healthError,
  healthLoading,
  runResult,
  isRunning,
}: OverviewCardsProps) {
  const recovery = runResult?.recovery_result ?? null;
  const verification = recovery?.verification ?? null;

  const isHealthy = health !== null && health.status === "ok";
  const connectionBadge = healthLoading
    ? "Checking"
    : isHealthy
      ? "Connected"
      : "Unavailable";

  const connectionTone = healthLoading
    ? "neutral"
    : isHealthy
      ? "success"
      : "danger";

  const execTone = isRunning
    ? "info"
    : !recovery
      ? "neutral"
      : recovery.is_success
        ? "success"
        : "danger";

  const verifyTone = !recovery
    ? "neutral"
    : recovery.is_verified
      ? "success"
      : verification
        ? "warning"
        : "neutral";

  const failedAttempts = recovery
    ? recovery.attempts.filter((a) => !a.task_result.is_success).length
    : 0;

  return (
    <section className="overview-grid" aria-label="Runtime overview">
      <article className={`metric-card metric-card--${connectionTone}`}>
        <div className="metric-card__header">
          <span className="metric-card__label">Runtime API</span>
          <Server size={16} className="metric-card__icon" />
        </div>
        <div className="metric-card__value-row">
          <span className={`status-dot status-dot--${connectionTone}`} />
          <span className="metric-card__value">{connectionBadge}</span>
        </div>
        <p className="metric-card__meta">
          {health
            ? `${health.runtime.toUpperCase()} v${health.version} · Python ${health.python_version}`
            : healthError
              ? "Start backend on 127.0.0.1:8000"
              : "Probing /api/health"}
        </p>
      </article>

      <article className={`metric-card metric-card--${execTone}`}>
        <div className="metric-card__header">
          <span className="metric-card__label">Execution Status</span>
          {recovery ? (
            recovery.is_success ? (
              <CheckCircle2 size={16} className="metric-card__icon" />
            ) : (
              <XCircle size={16} className="metric-card__icon" />
            )
          ) : (
            <Activity size={16} className="metric-card__icon" />
          )}
        </div>
        <div className="metric-card__value-row">
          <span className="metric-card__value metric-card__value--mono">
            {isRunning
              ? "RUNNING"
              : recovery
                ? recovery.status.toUpperCase()
                : "IDLE"}
          </span>
        </div>
        <p className="metric-card__meta">
          {recovery
            ? `Task: ${recovery.task_name}`
            : "Run a scenario to execute SHAR"}
        </p>
      </article>

      <article className="metric-card metric-card--neutral">
        <div className="metric-card__header">
          <span className="metric-card__label">Total Attempts</span>
          <GitBranch size={16} className="metric-card__icon" />
        </div>
        <div className="metric-card__value-row">
          <span className="metric-card__value">
            {recovery ? recovery.total_attempts : "—"}
          </span>
        </div>
        <p className="metric-card__meta">
          {recovery
            ? `${failedAttempts} failed · ${recovery.attempts.length - failedAttempts} succeeded`
            : "Tracks initial try + permitted retries"}
        </p>
      </article>

      <article className="metric-card metric-card--neutral">
        <div className="metric-card__header">
          <span className="metric-card__label">Elapsed Duration</span>
          <Clock size={16} className="metric-card__icon" />
        </div>
        <div className="metric-card__value-row">
          <span className="metric-card__value metric-card__value--mono">
            {recovery ? formatDurationMs(recovery.total_elapsed_ms) : "—"}
          </span>
        </div>
        <p className="metric-card__meta">
          {recovery
            ? `Includes backoff & verification`
            : "Measured end-to-end by orchestrator"}
        </p>
      </article>

      <article className={`metric-card metric-card--${verifyTone}`}>
        <div className="metric-card__header">
          <span className="metric-card__label">Output Verification</span>
          {recovery?.is_verified ? (
            <ShieldCheck size={16} className="metric-card__icon" />
          ) : (
            <ShieldAlert size={16} className="metric-card__icon" />
          )}
        </div>
        <div className="metric-card__value-row">
          <span className="metric-card__value metric-card__value--mono">
            {verification
              ? verification.status.toUpperCase()
              : recovery
                ? recovery.is_verified
                  ? "VERIFIED"
                  : "UNVERIFIED"
                : "—"}
          </span>
        </div>
        <p className="metric-card__meta">
          {verification
            ? `Verifier: ${verification.verifier_name}`
            : "Post-recovery OutputVerifier result"}
        </p>
      </article>
    </section>
  );
}
