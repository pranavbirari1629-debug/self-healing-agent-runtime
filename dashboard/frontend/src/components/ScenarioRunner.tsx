import {
  AlertTriangle,
  ChevronDown,
  ChevronRight,
  Cpu,
  Play,
  RefreshCw,
  Terminal,
} from "lucide-react";
import { useState } from "react";
import type { ScenarioMetadata, ScenarioRunResponse } from "../types";

interface ScenarioRunnerProps {
  scenarios: ScenarioMetadata[];
  selectedScenarioId: string;
  onSelectScenario: (scenarioId: string) => void;
  onRunScenario: () => void;
  isLoadingScenarios: boolean;
  scenariosError: string | null;
  isRunning: boolean;
  runError: string | null;
  runResult: ScenarioRunResponse | null;
  healthConnected: boolean;
}

export function ScenarioRunner({
  scenarios,
  selectedScenarioId,
  onSelectScenario,
  onRunScenario,
  isLoadingScenarios,
  scenariosError,
  isRunning,
  runError,
  runResult,
  healthConnected,
}: ScenarioRunnerProps) {
  const [showConfig, setShowConfig] = useState(false);

  const selectedScenario =
    scenarios.find((s) => s.scenario_id === selectedScenarioId) ?? null;

  const taskConfig = runResult?.task_config ?? null;
  const recovery = runResult?.recovery_result ?? null;

  return (
    <section className="panel" aria-labelledby="scenario-runner-heading">
      <div className="panel__header">
        <div className="panel__title-group">
          <Terminal size={17} className="panel__title-icon" />
          <h2 id="scenario-runner-heading" className="panel__title">
            Scenario Runner
          </h2>
          <span className="badge badge--demo">Demo Input → Real Runtime</span>
        </div>
        {recovery && (
          <div className="panel__header-meta">
            <span className="badge badge--runtime">
              Source: {runResult?.source}
            </span>
            <code className="mono-chip" title="Correlation ID">
              cid: {recovery.correlation_id}
            </code>
          </div>
        )}
      </div>

      <div className="panel__body">
        {scenariosError && (
          <div className="alert alert--danger" role="alert">
            <AlertTriangle size={16} />
            <div>
              <strong>Unable to load scenarios</strong>
              <p>{scenariosError}</p>
            </div>
          </div>
        )}

        {runError && (
          <div className="alert alert--danger" role="alert">
            <AlertTriangle size={16} />
            <div>
              <strong>Execution request failed</strong>
              <p>{runError}</p>
            </div>
          </div>
        )}

        <div className="runner-layout">
          <div className="runner-scenarios">
            {isLoadingScenarios ? (
              <div className="empty-state empty-state--compact">
                <RefreshCw size={16} className="spin" />
                <span>Loading scenarios from /api/scenarios...</span>
              </div>
            ) : scenarios.length === 0 ? (
              <div className="empty-state empty-state--compact">
                <span>No scenarios available. Ensure the backend API is running.</span>
              </div>
            ) : (
              <div className="scenario-list" role="radiogroup" aria-label="Available scenarios">
                {scenarios.map((scenario) => {
                  const isSelected = scenario.scenario_id === selectedScenarioId;
                  return (
                    <button
                      key={scenario.scenario_id}
                      type="button"
                      role="radio"
                      aria-checked={isSelected}
                      className={`scenario-card ${isSelected ? "scenario-card--selected" : ""}`}
                      onClick={() => onSelectScenario(scenario.scenario_id)}
                      disabled={isRunning}
                    >
                      <div className="scenario-card__top">
                        <span className="scenario-card__title">{scenario.title}</span>
                        <div className="scenario-card__badges">
                          {scenario.is_demonstration && (
                            <span className="badge badge--demo">Demo Scenario</span>
                          )}
                          <code className="mono-chip">{scenario.scenario_id}</code>
                        </div>
                      </div>
                      <p className="scenario-card__desc">{scenario.description}</p>
                      <div className="scenario-card__flow">
                        <span className="scenario-card__flow-label">Expected path:</span>
                        <span>{scenario.expected_flow}</span>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          <div className="runner-actions">
            <button
              type="button"
              className="btn-primary"
              onClick={onRunScenario}
              disabled={isRunning || !selectedScenario || !healthConnected}
            >
              {isRunning ? (
                <>
                  <RefreshCw size={16} className="spin" />
                  <span>Executing RecoveryOrchestrator...</span>
                </>
              ) : (
                <>
                  <Play size={16} />
                  <span>Run Selected Scenario</span>
                </>
              )}
            </button>
            <p className="runner-actions__hint">
              {!healthConnected
                ? "Backend disconnected. Start python -m dashboard.backend.server."
                : "Executes the deterministic task directly inside SHAR RecoveryOrchestrator."}
            </p>
          </div>
        </div>

        {taskConfig && (
          <div className="config-drawer">
            <button
              type="button"
              className="config-drawer__toggle"
              onClick={() => setShowConfig((prev) => !prev)}
              aria-expanded={showConfig}
            >
              {showConfig ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              <Cpu size={14} />
              <span>Executed TaskConfig Policy Snapshot</span>
              <code className="mono-chip">{taskConfig.name}</code>
              <span className="config-drawer__summary">
                max_retries={taskConfig.max_retries} · idempotent=
                {String(taskConfig.is_idempotent)} · backoff=
                {taskConfig.backoff_base_delay}s×{taskConfig.backoff_factor}
              </span>
            </button>

            {showConfig && (
              <div className="config-grid">
                <div className="kv-item">
                  <span className="kv-item__label">Task Name</span>
                  <code className="kv-item__value">{taskConfig.name}</code>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Idempotent</span>
                  <span className="kv-item__value">{String(taskConfig.is_idempotent)}</span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Retry on Timeout</span>
                  <span className="kv-item__value">
                    {String(taskConfig.safe_to_retry_on_timeout)}
                  </span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Max Retries</span>
                  <span className="kv-item__value">{taskConfig.max_retries}</span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Timeout</span>
                  <span className="kv-item__value">
                    {taskConfig.timeout_seconds !== null
                      ? `${taskConfig.timeout_seconds}s`
                      : "None"}
                  </span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Recovery Budget</span>
                  <span className="kv-item__value">
                    {taskConfig.recovery_budget_seconds !== null
                      ? `${taskConfig.recovery_budget_seconds}s`
                      : "None"}
                  </span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Backoff</span>
                  <span className="kv-item__value">
                    {taskConfig.backoff_base_delay}s × {taskConfig.backoff_factor} (max{" "}
                    {taskConfig.backoff_max_delay}s, jitter={String(taskConfig.jitter)})
                  </span>
                </div>
                <div className="kv-item">
                  <span className="kv-item__label">Hooks</span>
                  <span className="kv-item__value">
                    validator={String(taskConfig.has_validator)} · verifier=
                    {String(taskConfig.has_verifier)}
                  </span>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
