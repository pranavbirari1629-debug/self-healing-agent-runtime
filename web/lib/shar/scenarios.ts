import { execute, Fault, type Job } from "./runtime.ts";
export const scenarios = [
  ["Clean execution", "Return a checked result on the first attempt."],
  [
    "Transient connection",
    "A network reset interrupts an inventory read. Retry once and verify 24 records.",
  ],
  [
    "Persistent outage",
    "A read keeps failing. See what happens when the retry budget runs out.",
  ],
  [
    "Invalid schema",
    "A required field is missing. Repeating the request cannot fix the data.",
  ],
  [
    "Duplicate dispatch risk",
    "A delivery receipt is lost. Resending the order could create a duplicate.",
  ],
  [
    "Recovery budget",
    "The proposed delay exceeds the time available for recovery.",
  ],
  ["Verified read", "Check the exact number of items returned."],
  ["Unchecked answer", "Execute a task with no verifier attached."],
  [
    "Incomplete batch",
    "The import finishes with only 23 of the expected 24 records.",
  ],
  [
    "Backup inventory",
    "When the primary store fails, read and verify the backup copy.",
  ],
  ["Verifier outage", "The validation service itself raises an exception."],
  [
    "Delayed recovery",
    "The service returns on the third attempt. Compare the adaptive guard on and off.",
  ],
  [
    "Failed backup",
    "Both the primary store and its only backup are unavailable.",
  ],
  ["Stale backup", "The backup executes but returns an older inventory count."],
  ["Unknown failure", "An unexpected error has no registered recovery rule."],
  ["Empty payload", "An empty list fails structural validation on every read."],
];
export const labCases = [
  ...scenarios,
  [
    "Lost timeout response",
    "A timed-out operation may still be running. Check whether SHAR allows another attempt.",
  ],
];
export const outageIndex = labCases.length;
export const streamIndex = outageIndex + 1;
export const labOptions = [
  ...labCases,
  [
    "Gemini outage",
    "Explain the difference between a retry and a fallback in two sentences.",
  ],
  ["Streaming reply", "How does SHAR recover from a failure?"],
];
export function scenario(i: number): Job {
  if (i === scenarios.length)
    return {
      name: "Lost timeout response",
      idempotent: true,
      run: () => {
        throw new Fault("The request timed out without a receipt.", "timeout");
      },
    };
  if (!Number.isInteger(i) || !scenarios[i])
    throw new Fault("Unknown scenario.");
  let count = 0;
  const base: Job = {
    name: scenarios[i][0],
    idempotent: true,
    run: () => "24",
    check: "The returned record count must be exactly 24.",
    verify: (s) => s === "24",
    backoff: 40,
  };
  const down = (): never => {
    throw new Fault("The inventory service is unavailable.", "transient");
  };
  const malformed = (): never => {
    throw new Fault("Missing required batch ID.");
  };
  switch (i) {
    case 1:
    case 11:
      return {
        ...base,
        run: () => (++count < (i === 1 ? 2 : 3) ? down() : "24"),
      };
    case 2:
      return { ...base, run: down };
    case 3:
      return { ...base, run: malformed };
    case 4:
      return {
        ...base,
        run: () => {
          throw new Fault("No dispatch receipt was returned.", "transient");
        },
        idempotent: false,
      };
    case 5:
      return { ...base, run: down, budget: 250, backoff: 500 };
    case 7:
      return { ...base, verify: undefined };
    case 8:
      return { ...base, run: () => "23" };
    case 9:
    case 12:
    case 13:
      return {
        ...base,
        run: down,
        retries: 0,
        fallback: {
          ...base,
          name: "Inventory snapshot",
          run: i === 12 ? down : i === 13 ? () => "23" : base.run,
        },
      };
    case 10:
      return {
        ...base,
        verify: () => {
          throw new Error();
        },
      };
    case 14:
      return {
        ...base,
        run: () => {
          throw new Fault("Unrecognized failure.", "unknown");
        },
      };
    case 15:
      return {
        ...base,
        retries: 3,
        run: () => {
          throw new Fault("Expected a non-empty list.", "validation");
        },
      };
    default:
      return base;
  }
}
export async function benchmark() {
  const rows = [];
  for (const mode of [
    "Single attempt",
    "Standard",
    "With memory",
    "Adaptive",
  ]) {
    const memory: { task: string; status: string }[] = [];
    const runs = [];
    for (let i = 0; i < scenarios.length; i++) {
      const r = await execute(scenario(i), {
        demo: true,
        single: mode === "Single attempt",
        simulation: true,
        guard: mode === "Adaptive",
      });
      if (
        mode === "With memory" &&
        r.attempts.some(
          (a) =>
            a.action === "Retry" ||
            a.action === "Fallback" ||
            (a.cause === "transient" && r.status === "failed_budget_exceeded"),
        )
      )
        memory.push({ task: r.name, status: r.status });
      runs.push({
        name: r.name,
        status: r.status,
        verification: r.verdict,
        attempts: r.attempts.length,
      });
    }
    rows.push({
      mode,
      runs,
      memory,
      verified: runs.filter((r) => r.verification === "verified").length,
      completed: runs.filter((r) => /^(succeeded|recovered)/.test(r.status))
        .length,
      attempts: runs.reduce((n, r) => n + r.attempts, 0),
    });
  }
  return rows;
}
export type Report = Awaited<ReturnType<typeof benchmark>>;
