"use client";
import { useState } from "react";
import {
  CloudOff,
  DatabaseBackup,
  PackageCheck,
  ChevronRight,
  ChevronDown,
  CheckCircle2,
  FileCheck2,
  Ban,
  TriangleAlert,
  RotateCw,
  Download,
  Search,
  Trash2,
  FlaskConical,
  Plus,
  X,
  Layers,
} from "lucide-react";
import { nice, successful, download, type Run } from "./results";
import { operations, presets, type Flow } from "../lib/shar/workflows";

import { labOptions as labCases } from "../lib/shar/scenarios";
function isCase(r: Run) {
  return r.demo && labCases.some((x) => x[0] === r.name);
}
function status(r: Run) {
  if (r.status.startsWith("failed_provider_"))
    return [
      r.status === "failed_provider_rate_limit"
        ? "Rate limited"
        : r.status === "failed_provider_timeout"
          ? "Timed out"
          : r.status === "failed_provider_unavailable"
            ? "Unavailable"
            : "Model error",
      "peach",
      TriangleAlert,
    ] as const;
  if (!successful(r.status)) {
    if (
      r.status === "failed_non_idempotent" ||
      r.status === "failed_timeout_unsafe"
    )
      return ["Blocked", "peach", Ban] as const;
    if (r.status === "escalated")
      return ["Escalated", "peach", TriangleAlert] as const;
    return ["Stopped", "red", Ban] as const;
  }
  if (r.verdict === "failed")
    return ["Check failed", "red", TriangleAlert] as const;
  if (r.verdict === "inconclusive")
    return ["Inconclusive", "peach", TriangleAlert] as const;
  if (r.status.includes("retry"))
    return ["Recovered", "teal", RotateCw] as const;
  if (r.status.includes("fallback"))
    return ["Fallback", "blue", DatabaseBackup] as const;
  return ["Completed", "teal", CheckCircle2] as const;
}
export function RunList({
  rows,
  samples = false,
  onView,
  remove,
}: {
  rows: Run[];
  samples?: boolean;
  onView: (r: Run) => void;
  remove?: (r: Run) => void;
}) {
  return (
    <div className="run-list">
      <div className="run-grid run-header">
        <span>{samples ? "Scenario" : "Task"}</span>
        <span>Outcome</span>
        <span>Attempts</span>
        <span>{samples ? "Duration" : "Time"}</span>
        <span />
      </div>
      {rows.map((r, i) => {
        const [label, tone, Icon] = status(r);
        const Symbol = samples
          ? [CloudOff, DatabaseBackup, PackageCheck][i]
          : r.flow
            ? Layers
            : r.demo
              ? FlaskConical
              : FileCheck2;
        return (
          <div key={r.id} className="run-row">
            <button className="run-grid" onClick={() => onView(r)}>
              <span className="row-title">
                <Symbol />
                <span>
                  {samples || isCase(r) ? r.name : r.task}
                  <small>
                    {!samples &&
                      (isCase(r) ? (r.policy ?? "Standard") : r.name) + " · "}
                    {!successful(r.status) ? "No output" : nice(r.verdict)}
                  </small>
                </span>
              </span>
              <span className={"badge " + tone}>
                <Icon />
                {label}
              </span>
              <span className="num">{r.attempts.length}</span>
              <span className="num">
                {samples
                  ? r.elapsed + " ms"
                  : new Date(r.time).toLocaleTimeString([], {
                      hour: "2-digit",
                      minute: "2-digit",
                    })}
              </span>
              <ChevronRight />
            </button>
            {remove && (
              <button
                className="icon delete"
                title="Remove from history"
                aria-label={"Remove " + r.name + " from history"}
                onClick={() => remove(r)}
              >
                <Trash2 />
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}

export function Archive({
  rows,
  onView,
  remove,
  clear,
}: {
  rows: Run[];
  onView: (r: Run) => void;
  remove: (r: Run) => void;
  clear: () => void;
}) {
  const [query, search] = useState(""),
    [filter, set] = useState("All runs");
  const filtered = rows.filter(
    (r) =>
      (
        r.task +
        " " +
        r.name +
        " " +
        (r.answeredBy ?? "") +
        " " +
        r.attempts.map((a) => [a.name, a.error].join(" ")).join(" ") +
        " " +
        r.policy +
        " " +
        nice(r.status) +
        " " +
        r.id +
        " " +
        r.verdict
      )
        .toLowerCase()
        .includes(query.trim().toLowerCase()) &&
      (filter === "All runs" ||
        (filter === "Verified" && r.verdict === "verified") ||
        (filter === "Needs review" && r.verdict !== "verified") ||
        (filter === "Recovered" && r.status.startsWith("recovered")) ||
        (filter === "Demos" && r.demo)),
  );
  return (
    <>
      <div className="line wrap">
        <h1>Run history</h1>
        {rows.length > 0 && (
          <div className="chips">
            <button
              className="quiet"
              disabled={!filtered.length}
              onClick={() =>
                download("shar-runs.json", JSON.stringify(filtered, null, 2))
              }
            >
              <Download />
              Export {filtered.length}
            </button>
            <button className="quiet" onClick={clear}>
              <Trash2 />
              Clear history
            </button>
          </div>
        )}
      </div>
      <p>
        Up to 20 runs are kept in this tab. Downloads include inputs, outputs
        and traces.
      </p>
      {rows.length > 0 && (
        <div className="line wrap">
          <label className="search grow">
            <Search />
            <input
              type="search"
              value={query}
              placeholder="Search tasks, tools or run IDs"
              aria-label="Search history"
              onChange={(e) => search(e.target.value)}
            />
          </label>
          <label className="select">
            <select
              aria-label="Filter runs"
              value={filter}
              onChange={(e) => set(e.target.value)}
            >
              {[
                "All runs",
                "Verified",
                "Needs review",
                "Recovered",
                "Demos",
              ].map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
            <ChevronDown />
          </label>
        </div>
      )}
      {filtered.length ? (
        <RunList rows={filtered} onView={onView} remove={remove} />
      ) : (
        <p>
          {rows.length
            ? "No matching runs."
            : "Your first run will appear here."}
        </p>
      )}
    </>
  );
}
export function Comparison({
  runs,
  current,
  view,
}: {
  runs: Run[];
  current: Run;
  view: (r: Run) => void;
}) {
  return (
    <section className="stack">
      <div className="line wrap">
        <h2>
          {current.name === "Gemini outage"
            ? "Model availability"
            : "Compare policies"}
        </h2>
        <button
          className="quiet"
          onClick={() =>
            download("shar-comparison.json", JSON.stringify(runs, null, 2))
          }
        >
          <Download />
          Export comparison
        </button>
      </div>
      <div className="compare">
        {runs.map((r) => {
          const [label, tone, Icon] = status(r);
          return (
            <button
              key={r.id}
              onClick={() => view(r)}
              aria-pressed={r.id === current.id}
            >
              <b>{r.policy}</b>
              <span className={"badge " + tone}>
                <Icon />
                {label}
              </span>
              <small>
                {r.attempts.length}{" "}
                {r.attempts.length === 1 ? "attempt" : "attempts"} · {r.elapsed}{" "}
                ms
              </small>
            </button>
          );
        })}
      </div>
    </section>
  );
}

export function Workflow({
  flow,
  set,
  run,
}: {
  flow: Flow;
  set: (f: Flow) => void;
  run: () => void;
}) {
  const { commands, faultAt, input } = flow;
  return (
    <>
      <h1>Workflows</h1>
      <p>
        Pass each output to the next tool. A failed step stops the workflow.
        Only the failing step can retry.
      </p>
      <div className="chips">
        {presets.map((p) => (
          <button
            className="secondary"
            key={p.label}
            onClick={() => set(p.flow)}
          >
            {p.label}
          </button>
        ))}
      </div>
      <section className="box stack">
        <label htmlFor="flow-input">
          <b>Input data</b>
        </label>
        <textarea
          id="flow-input"
          className="flow-data"
          rows={4}
          maxLength={12000}
          value={input}
          onChange={(e) => set({ ...flow, input: e.target.value })}
        />
        <div className="line">
          <h3>Steps</h3>
          <button
            className="quiet"
            disabled={commands.length >= 5}
            onClick={() =>
              set({ ...flow, commands: [...commands, "Count words"] })
            }
          >
            <Plus />
            Add step
          </button>
        </div>
        {commands.map((cmd, i) => (
          <div key={i} className="line">
            <code>{i + 1}</code>
            <label className="select grow">
              <select
                value={cmd}
                aria-label={"Step " + (i + 1)}
                onChange={(e) =>
                  set({
                    ...flow,
                    commands: commands.map((c, j) =>
                      i === j ? e.target.value : c,
                    ),
                  })
                }
              >
                {operations.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
              <ChevronDown />
            </label>
            <button
              aria-label={"Remove step " + (i + 1)}
              className="icon"
              disabled={commands.length <= 2}
              onClick={() =>
                set({
                  ...flow,
                  commands: commands.filter((_, j) => i !== j),
                  faultAt: 0,
                })
              }
            >
              <X />
            </button>
          </div>
        ))}
        <div className="line wrap">
          <label className="select">
            <select
              aria-label="Inject a transient failure"
              value={faultAt}
              onChange={(e) => set({ ...flow, faultAt: +e.target.value })}
            >
              <option value={0}>No injected failure</option>
              {commands.map((_, i) => (
                <option key={i} value={i + 1}>
                  Fail once at step {i + 1}
                </option>
              ))}
            </select>
            <ChevronDown />
          </label>
          <button className="primary" disabled={!input.trim()} onClick={run}>
            <Layers />
            Run workflow
          </button>
        </div>
      </section>
    </>
  );
}
