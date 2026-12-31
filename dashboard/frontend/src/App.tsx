import { useState, useEffect } from "react";
import {
  Activity,
  GitCompare,
  CheckCircle2,
  ScanLine,
  FileQuestion,
  AlertCircle,
  DatabaseZap,
  History,
  HelpCircle,
  ListX,
  TimerOff,
  Moon,
  Sun,
  Bot,
  ChartNoAxesColumn,
  Layers,
  Play,
  RefreshCw,
  WifiOff,
  CopyX,
  DatabaseBackup,
  ListChecks,
  FileWarning,
  Clock3,
  TimerReset,
  Unplug,
  ArrowRight,
  ShieldCheck,
  Download,
  ChevronRight,
} from "lucide-react";
import {
  compareScenario,
  fetchHealth,
  fetchScenarios,
  runScenarioRequest,
} from "./api";
import type {
  HealthResponse,
  ScenarioMetadata,
  ScenarioRunResponse,
} from "./types";
import { human, Trace, ExportButton } from "./components/Trace";
import { StructuredLogsPanel } from "./components/StructuredLogsPanel";
import { AgentView, Benchmarks } from "./components/Experiments";

const icons = [
  WifiOff,
  CopyX,
  DatabaseBackup,
  ListChecks,
  FileWarning,
  Clock3,
  TimerReset,
  Unplug,
  CheckCircle2,
  ScanLine,
  FileQuestion,
  AlertCircle,
  DatabaseZap,
  History,
  HelpCircle,
  ListX,
  TimerOff,
];
const pages = ["Recovery lab", "Agent", "Benchmarks"];
const pageIcons = [Layers, Bot, ChartNoAxesColumn];
export function App() {
  const [dark, theme] = useState(() => {
    try {
      return localStorage.getItem("shar-theme") === "dark";
    } catch {
      return false;
    }
  });
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    try {
      localStorage.setItem("shar-theme", dark ? "dark" : "light");
    } catch {}
  }, [dark]);
  const [comparison, setComparison] = useState<ScenarioRunResponse[]>([]);
  const [page, setPage] = useState(0);
  const [health, setHealth] = useState<HealthResponse>();
  const [list, setList] = useState<ScenarioMetadata[]>([]);
  const [index, setIndex] = useState(0);
  const [adaptive, setAdaptive] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [run, setRun] = useState<ScenarioRunResponse>();
  const [refresh, setRefresh] = useState(0);
  const active = list[index];
  async function compare(s: ScenarioMetadata) {
    clear();
    setBusy(true);
    try {
      const results = await compareScenario(s.scenario_id);
      if (results.length !== 3) throw new Error("Incomplete comparison.");
      setComparison(results);
      setRun(results[adaptive ? 2 : 1]);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Comparison failed.");
    } finally {
      setBusy(false);
    }
  }
  function clear() {
    setComparison([]);
    setRun(undefined);
    setError("");
  }
  async function execute(
    s: ScenarioMetadata,
    guard: boolean,
    signal?: AbortSignal,
  ) {
    clear();
    setBusy(true);
    try {
      const result = await runScenarioRequest(s.scenario_id, guard, signal);
      if (!signal?.aborted) setRun(result);
    } catch (e) {
      if (!signal?.aborted)
        setError(e instanceof Error ? e.message : "Run failed.");
    } finally {
      if (!signal?.aborted) setBusy(false);
    }
  }
  useEffect(() => {
    const ac = new AbortController();
    const signal = ac.signal;
    async function load() {
      setHealth(undefined);
      clear();
      setBusy(true);
      setList([]);
      setIndex(0);
      setAdaptive(false);
      try {
        const [h, data] = await Promise.all([
          fetchHealth(signal),
          fetchScenarios(signal),
        ]);
        if (signal.aborted) return;
        setHealth(h);
        setList(data.scenarios);
        if (data.scenarios.length)
          await execute(data.scenarios[0], false, signal);
        else setBusy(false);
      } catch (e) {
        if (!signal.aborted) {
          setError(e instanceof Error ? e.message : "Connection failed");
          setBusy(false);
        }
      }
    }
    void load();
    return () => ac.abort();
  }, [refresh]);
  return (
    <>
      <header>
        <div className="wrap top">
          <div className="brand">
            <span className="logo">
              <Activity size={25} strokeWidth={2.5} />
            </span>
            SHAR
          </div>
          <nav>
            {pages.map((p, i) => {
              const Icon = pageIcons[i];
              return (
                <button
                  key={p}
                  aria-current={page === i ? "page" : undefined}
                  onClick={() => setPage(i)}
                >
                  <Icon size={17} />
                  {p}
                </button>
              );
            })}
          </nav>
          <div className="connect">
            <button
              aria-label={dark ? "Use light theme" : "Use dark theme"}
              title="Switch theme"
              onClick={() => theme(!dark)}
            >
              {dark ? <Sun size={17} /> : <Moon size={17} />}
            </button>
            <span className={"dot " + (health ? "ok" : "")} />
            {health ? "Local runtime" : busy ? "Connecting" : "Offline"}
            <button
              aria-label="Reconnect and reset lab"
              title="Reconnect and reset lab"
              disabled={busy}
              onClick={() => setRefresh((n) => n + 1)}
            >
              <RefreshCw size={15} />
            </button>
          </div>
        </div>
      </header>
      <main className="wrap">
        <div className="page-title">
          <div>
            <small>SELF-HEALING AGENT RUNTIME</small>
            <h1>
              {["Recovery lab", "Agent workspace", "Benchmark results"][page]}
            </h1>
          </div>
          {page === 0 && run && (
            <ExportButton data={run} name={run.recovery_result.correlation_id}>
              <Download size={16} />
              Export run
            </ExportButton>
          )}
        </div>
        {!health && (
          <div className="card notice" role="status">
            {error || "Connecting to SHAR…"}
          </div>
        )}
        <div hidden={page !== 0 || !health}>
          <div className="workspace">
            <aside className="card">
              <div className="heading">
                <h2>Scenarios</h2>
                <span className="counter">{list.length}</span>
              </div>
              {list.map((s, i) => {
                const Icon = icons[i] ?? Activity;
                return (
                  <button
                    key={s.scenario_id}
                    aria-pressed={index === i}
                    disabled={busy}
                    onClick={() => {
                      if (i !== index) {
                        clear();
                        setIndex(i);
                      }
                    }}
                  >
                    <Icon size={18} />
                    {s.title}
                    {i === index && <ChevronRight size={15} />}
                  </button>
                );
              })}
              <div className="asideNote">
                <ShieldCheck size={17} />
                <span>
                  Simulated failures
                  <br />
                  Real runtime results
                </span>
              </div>
            </aside>
            <div className="stack">
              {active ? (
                <section className="card controls">
                  <div className="line">
                    <div>
                      <h2>{active.title}</h2>
                      <p>{active.description}</p>
                    </div>
                    <div className="lab-actions">
                      <button
                        className="primary"
                        disabled={busy}
                        onClick={() => execute(active, adaptive)}
                      >
                        <Play size={16} fill="currentColor" />
                        {busy ? "Running…" : "Run scenario"}
                      </button>
                      <button
                        className="secondary"
                        disabled={busy}
                        onClick={() => compare(active)}
                      >
                        <GitCompare size={15} />
                        Compare policies
                      </button>
                    </div>
                  </div>
                  <div className="options">
                    <label>
                      <input
                        type="checkbox"
                        role="switch"
                        checked={adaptive}
                        disabled={busy}
                        onChange={(e) => {
                          clear();
                          setAdaptive(e.target.checked);
                        }}
                      />
                      Adaptive guard
                    </label>
                    <span>
                      {adaptive
                        ? "Escalate after two matching failures if another retry is allowed."
                        : "Standard recovery policy"}
                    </span>
                  </div>
                </section>
              ) : (
                <section className="card notice">
                  No scenarios available.
                </section>
              )}
              {error && (
                <div className="card notice bad" role="alert">
                  {error} Reconnect or try again.
                </div>
              )}
              {comparison.length === 3 && (
                <section className="card">
                  <div className="heading">
                    <h2>Compare policies</h2>
                    <ExportButton name="shar-policies" data={comparison}>
                      <Download size={16} />
                      Export comparison
                    </ExportButton>
                  </div>
                  <p>Select a policy to inspect its attempts and logs.</p>
                  <div className="policy-cards">
                    {comparison.map((record) => {
                      const r = record.recovery_result;
                      return (
                        <button
                          key={r.correlation_id}
                          aria-pressed={record === run}
                          onClick={() => setRun(record)}
                        >
                          {record.policy}
                          <span
                            className={
                              r.is_verified
                                ? "good"
                                : r.is_success
                                  ? "warn"
                                  : "bad"
                            }
                          >
                            {r.is_success
                              ? human(r.verification?.status ?? "unverified")
                              : r.status === "escalated"
                                ? "Escalated"
                                : "Stopped"}
                          </span>
                          <code>
                            {r.total_attempts}{" "}
                            {r.total_attempts === 1 ? "attempt" : "attempts"} ·{" "}
                            {r.total_elapsed_ms.toFixed(1)} ms
                          </code>
                        </button>
                      );
                    })}
                  </div>
                </section>
              )}
              {run ? (
                <Trace
                  key={run.recovery_result.correlation_id}
                  result={run.recovery_result}
                  config={run.task_config}
                />
              ) : (
                active &&
                !error && (
                  <section className="card notice" role="status">
                    {busy ? (
                      "Executing task…"
                    ) : (
                      <>
                        <small>EXPECTED PATH</small>
                        <h3>{active.expected_flow}</h3>
                        <button onClick={() => execute(active, adaptive)}>
                          Run to inspect the actual outcome{" "}
                          <ArrowRight size={16} />
                        </button>
                      </>
                    )}
                  </section>
                )
              )}
            </div>
          </div>
          {run && (
            <StructuredLogsPanel
              key={run.recovery_result.correlation_id}
              runResult={run}
            />
          )}
        </div>
        <div hidden={page !== 1 || !health}>
          <AgentView live={!!health?.live_enabled} />
        </div>
        <div hidden={page !== 2 || !health}>
          <Benchmarks />
        </div>
        <footer>
          SHAR {health && "v" + health.version} <span>Pranav Birari</span>
          {health && <code>Python {health.python_version}</code>}
        </footer>
      </main>
    </>
  );
}
export default App;
