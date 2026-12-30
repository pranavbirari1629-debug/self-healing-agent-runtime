import { Activity, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import {
  DashboardApiError,
  fetchHealth,
  fetchScenarios,
  runScenarioRequest,
} from "./api";
import { FailureDiagnosisPolicy } from "./components/FailureDiagnosisPolicy";
import { OverviewCards } from "./components/OverviewCards";
import { RecoveryTimeline } from "./components/RecoveryTimeline";
import { ScenarioRunner } from "./components/ScenarioRunner";
import { StructuredLogsPanel } from "./components/StructuredLogsPanel";
import { VerificationPanel } from "./components/VerificationPanel";
import type {
  HealthResponse,
  ScenarioMetadata,
  ScenarioRunResponse,
} from "./types";

function formatErrorMessage(err: unknown): string {
  if (err instanceof DashboardApiError) {
    return `${err.message} (HTTP ${err.statusCode})`;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return "Unexpected communication error with SHAR backend.";
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [scenarios, setScenarios] = useState<ScenarioMetadata[]>([]);
  const [scenariosLoading, setScenariosLoading] = useState(true);
  const [scenariosError, setScenariosError] = useState<string | null>(null);
  const [selectedScenarioId, setSelectedScenarioId] = useState("");

  const [isRunning, setIsRunning] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<ScenarioRunResponse | null>(null);
  const [selectedAttemptNumber, setSelectedAttemptNumber] = useState<number | null>(
    null
  );

  const loadBackendMetadata = useCallback(async () => {
    setHealthLoading(true);
    setScenariosLoading(true);
    setHealthError(null);
    setScenariosError(null);

    try {
      const healthData = await fetchHealth();
      setHealth(healthData);
    } catch (err) {
      setHealth(null);
      setHealthError(formatErrorMessage(err));
    } finally {
      setHealthLoading(false);
    }

    try {
      const scenariosData = await fetchScenarios();
      setScenarios(scenariosData.scenarios);
      setSelectedScenarioId((prev) => {
        if (
          prev &&
          scenariosData.scenarios.some((item) => item.scenario_id === prev)
        ) {
          return prev;
        }
        return scenariosData.scenarios[0]?.scenario_id ?? "";
      });
    } catch (err) {
      setScenarios([]);
      setScenariosError(formatErrorMessage(err));
    } finally {
      setScenariosLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadBackendMetadata();
  }, [loadBackendMetadata]);

  const handleRunScenario = useCallback(async () => {
    if (!selectedScenarioId || isRunning) {
      return;
    }
    setIsRunning(true);
    setRunError(null);

    try {
      const result = await runScenarioRequest(selectedScenarioId);
      setRunResult(result);

      const primaryAttempt =
        result.recovery_result.attempts.find(
          (a) => a.diagnosis !== null || a.decision !== null
        ) ?? result.recovery_result.attempts[0];
      setSelectedAttemptNumber(primaryAttempt ? primaryAttempt.attempt_number : null);
    } catch (err) {
      setRunError(formatErrorMessage(err));
    } finally {
      setIsRunning(false);
    }
  }, [selectedScenarioId, isRunning]);

  const healthConnected = health !== null && health.status === "ok";

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar__brand">
          <div className="topbar__logo" aria-hidden="true">
            <Activity size={20} />
          </div>
          <div>
            <h1 className="topbar__title">
              SHAR — Self-Healing Agent Runtime
              <span className="badge badge--info">Local Console</span>
            </h1>
            <p className="topbar__subtitle">
              Deterministic execution, failure classification, diagnosis, bounded recovery
              policy &amp; output verification
            </p>
          </div>
        </div>

        <div className="topbar__actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => void loadBackendMetadata()}
            disabled={healthLoading || scenariosLoading}
          >
            <RefreshCw
              size={14}
              className={healthLoading || scenariosLoading ? "spin" : ""}
            />
            <span>Refresh Runtime</span>
          </button>
        </div>
      </header>

      <OverviewCards
        health={health}
        healthError={healthError}
        healthLoading={healthLoading}
        runResult={runResult}
        isRunning={isRunning}
      />

      <main className="dashboard-grid">
        <div className="grid-span-12">
          <ScenarioRunner
            scenarios={scenarios}
            selectedScenarioId={selectedScenarioId}
            onSelectScenario={setSelectedScenarioId}
            onRunScenario={() => void handleRunScenario()}
            isLoadingScenarios={scenariosLoading}
            scenariosError={scenariosError}
            isRunning={isRunning}
            runError={runError}
            runResult={runResult}
            healthConnected={healthConnected}
          />
        </div>

        <div className="grid-span-7">
          <RecoveryTimeline
            runResult={runResult}
            selectedAttemptNumber={selectedAttemptNumber}
            onSelectAttempt={setSelectedAttemptNumber}
          />
        </div>

        <div className="grid-span-5">
          <VerificationPanel runResult={runResult} />
        </div>

        <div className="grid-span-12">
          <FailureDiagnosisPolicy
            runResult={runResult}
            selectedAttemptNumber={selectedAttemptNumber}
            onSelectAttempt={setSelectedAttemptNumber}
          />
        </div>

        <div className="grid-span-12">
          <StructuredLogsPanel runResult={runResult} />
        </div>
      </main>
    </div>
  );
}
export default App;
