import type { Trace } from "./runtime.ts";
import type { Run } from "../../app/results";
export const historyKey = "shar-tab-runs";
function safeTrace(item: Trace) {
  return (
    !!item &&
    [
      item.id,
      item.name,
      item.status,
      item.verdict,
      item.answer,
      item.reason,
      item.time,
    ].every((x) => typeof x === "string") &&
    Number.isFinite(item.elapsed) &&
    Number.isFinite(Date.parse(item.time)) &&
    Array.isArray(item.attempts) &&
    item.attempts.length > 0 &&
    item.attempts.every(
      (a) =>
        a &&
        [a.name, a.action, a.reason].every((x) => typeof x === "string") &&
        [a.error, a.cause].every(
          (x) => x === undefined || typeof x === "string",
        ) &&
        Number.isFinite(a.ms) &&
        Number.isFinite(a.wait),
    )
  );
}
export function isSavedRun(r: Run) {
  return (
    safeTrace(r) &&
    typeof r.task === "string" &&
    [r.expected, r.answeredBy, r.filename, r.check, r.policy].every(
      (v) => v === undefined || typeof v === "string",
    ) &&
    (r.steps === undefined ||
      (Array.isArray(r.steps) && r.steps.every(safeTrace))) &&
    (r.flow === undefined ||
      (!!r.flow &&
        typeof r.flow.input === "string" &&
        Array.isArray(r.flow.commands) &&
        r.flow.commands.every((c) => typeof c === "string")))
  );
}
// Keep the in-memory list intact. A single large response must not evict
// every other run from the tab when the browser's quota is exhausted.
export function storeRuns(
  target: Pick<Storage, "setItem" | "removeItem">,
  runs: Run[],
) {
  if (!runs.length) {
    target.removeItem(historyKey);
    return true;
  }
  try {
    target.setItem(historyKey, JSON.stringify(runs));
    return true;
  } catch (e) {
    if (!(e instanceof Error) || e.name !== "QuotaExceededError") throw e;
  }
  const saved: Run[] = [];
  for (const r of runs) {
    try {
      target.setItem(historyKey, JSON.stringify([...saved, r]));
      saved.push(r);
    } catch (e) {
      if (!(e instanceof Error) || e.name !== "QuotaExceededError") throw e;
    }
  }
  if (!saved.length) target.removeItem(historyKey);
  return saved.length === runs.length;
}
