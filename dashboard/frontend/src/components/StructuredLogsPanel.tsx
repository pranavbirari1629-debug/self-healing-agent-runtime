import {
  ChevronDown,
  ChevronRight,
  Filter,
  Search,
  Terminal,
} from "lucide-react";
import { useMemo, useState } from "react";
import type { ScenarioRunResponse, StructuredLogEntry } from "../types";

interface StructuredLogsPanelProps {
  runResult: ScenarioRunResponse | null;
}

const LOG_LEVELS = ["ALL", "INFO", "WARNING", "ERROR"] as const;
type LogLevelFilter = (typeof LOG_LEVELS)[number];

function formatTimestamp(isoTimestamp: string): string {
  const parsed = new Date(isoTimestamp);
  if (Number.isNaN(parsed.getTime())) {
    return isoTimestamp;
  }
  return parsed.toISOString().replace("T", " ").replace("Z", " UTC");
}

function getLevelClass(level: string): string {
  switch (level.toUpperCase()) {
    case "ERROR":
    case "CRITICAL":
      return "badge--danger";
    case "WARNING":
      return "badge--warning";
    case "INFO":
      return "badge--info";
    default:
      return "badge--neutral";
  }
}

function extractContextChips(
  entry: StructuredLogEntry,
): Array<{ key: string; value: string }> {
  const chips: Array<{ key: string; value: string }> = [];
  const candidateKeys: Array<keyof StructuredLogEntry> = [
    "attempt_number",
    "task_name",
    "outcome",
    "failure_type",
    "status",
    "terminal_status",
    "verification",
    "verification_status",
    "attempts",
    "total_attempts",
    "delay_seconds",
    "execution_time_ms",
  ];

  for (const key of candidateKeys) {
    const val = entry[key];
    if (val !== undefined && val !== null && val !== "") {
      chips.push({ key: String(key), value: String(val) });
    }
  }
  return chips;
}

export function StructuredLogsPanel({ runResult }: StructuredLogsPanelProps) {
  const [levelFilter, setLevelFilter] = useState<LogLevelFilter>("ALL");
  const [searchQuery, setSearchQuery] = useState("");
  const [expandedRows, setExpandedRows] = useState<Record<number, boolean>>({});

  const logs = runResult?.logs ?? [];

  const filteredLogs = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    return logs
      .map((entry, idx) => ({ entry, idx }))
      .filter(({ entry }) => {
        if (
          levelFilter !== "ALL" &&
          entry.level.toUpperCase() !== levelFilter
        ) {
          return false;
        }
        if (!query) {
          return true;
        }
        return JSON.stringify(entry).toLowerCase().includes(query);
      });
  }, [logs, levelFilter, searchQuery]);

  const toggleRow = (idx: number) => {
    setExpandedRows((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <section className="panel" aria-labelledby="logs-heading">
      <div className="panel__header panel__header--wrap">
        <div className="panel__title-group">
          <Terminal size={17} className="panel__title-icon" />
          <h2 id="logs-heading" className="panel__title">
            Structured Execution Logs
          </h2>
          <span className="badge badge--neutral">
            {logs.length} record{logs.length === 1 ? "" : "s"}
          </span>
        </div>

        <div className="logs-controls">
          <div
            className="level-filter"
            role="group"
            aria-label="Filter log level"
          >
            <Filter size={13} className="level-filter__icon" />
            {LOG_LEVELS.map((lvl) => (
              <button
                key={lvl}
                type="button"
                className={`filter-pill ${levelFilter === lvl ? "filter-pill--active" : ""}`}
                onClick={() => setLevelFilter(lvl)}
              >
                {lvl}
              </button>
            ))}
          </div>

          <label className="search-box">
            <Search size={14} className="search-box__icon" />
            <input
              type="search"
              placeholder="Filter logs..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Search structured logs"
            />
          </label>
        </div>
      </div>

      <div className="panel__body">
        {logs.length === 0 ? (
          <div className="empty-state">
            <Terminal size={22} />
            <div>
              <p className="empty-state__title">
                No structured logs captured yet
              </p>
              <p className="empty-state__desc">
                SHAR emits structured JSON records via JsonFormatter on every
                lifecycle step. Run a scenario to inspect real logs captured
                from the run-scoped handler.
              </p>
            </div>
          </div>
        ) : filteredLogs.length === 0 ? (
          <div className="empty-state empty-state--compact">
            <p className="empty-state__desc">
              No log records match level &ldquo;{levelFilter}&rdquo;
              {searchQuery ? ` and query "${searchQuery}"` : ""}.
            </p>
          </div>
        ) : (
          <div className="log-list">
            {filteredLogs.map(({ entry, idx }) => {
              const isExpanded = Boolean(expandedRows[idx]);
              const chips = extractContextChips(entry);

              return (
                <div
                  key={`${entry.timestamp}-${idx}`}
                  className={`log-row ${isExpanded ? "log-row--expanded" : ""}`}
                >
                  <button
                    type="button"
                    className="log-row__summary"
                    onClick={() => toggleRow(idx)}
                    aria-expanded={isExpanded}
                  >
                    <span className="log-row__chevron">
                      {isExpanded ? (
                        <ChevronDown size={14} />
                      ) : (
                        <ChevronRight size={14} />
                      )}
                    </span>
                    <code className="log-row__time">
                      {formatTimestamp(entry.timestamp)}
                    </code>
                    <span className={`badge ${getLevelClass(entry.level)}`}>
                      {entry.level}
                    </span>
                    <code className="log-row__logger">{entry.logger}</code>
                    <span className="log-row__message">{entry.message}</span>
                  </button>

                  {chips.length > 0 && (
                    <div className="log-row__chips">
                      {chips.map((chip) => (
                        <span
                          key={chip.key}
                          className="mono-chip mono-chip--subtle"
                        >
                          {chip.key}={chip.value}
                        </span>
                      ))}
                    </div>
                  )}

                  {isExpanded && (
                    <div className="log-row__details">
                      <pre className="json-pre">
                        {JSON.stringify(entry, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
