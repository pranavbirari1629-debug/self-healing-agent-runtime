import { execute, Fault, type Job, type Trace } from "./runtime.ts";
import { builtin } from "./tools.ts";

// Only literal registered commands can run. Intermediate values are data, never commands.
export const operations = [
  "CSV to JSON",
  "Format JSON",
  "Minify JSON",
  "Extract emails",
  "Extract URLs",
  "Sort and remove duplicates",
  "Sort descending",
  "Lowercase",
  "Uppercase",
  "Find keywords",
  "Summarize",
  "Count words",
  "Analyze numbers",
  "Analyze CSV",
  "Analyze logs",
];
export type Flow = { input: string; commands: string[]; faultAt: number };
export const presets: { label: string; flow: Flow }[] = [
  {
    label: "Clean contact list",
    flow: {
      input:
        "Sales <zoe@example.org>\nSupport <alex@example.org>\nTeam <zoe@example.org>",
      commands: ["Extract emails", "Sort and remove duplicates"],
      faultAt: 2,
    },
  },
  {
    label: "Compact table",
    flow: {
      input: "City,Score\nPune,83\nMumbai,91",
      commands: ["CSV to JSON", "Minify JSON"],
      faultAt: 0,
    },
  },
  {
    label: "Unique number statistics",
    flow: {
      input: "80, 75, 110, 90, 110, 75",
      commands: ["Sort and remove duplicates", "Analyze numbers"],
      faultAt: 0,
    },
  },
];
export function withFault(job: Job): Job {
  let failed = false;
  return {
    ...job,
    run: () => {
      if (!failed) {
        failed = true;
        throw new Fault("Injected one-time connection failure.", "transient");
      }
      return job.run();
    },
  };
}
export async function runFlow(flow: Flow, guard: boolean) {
  if (
    !flow ||
    typeof flow.input !== "string" ||
    !flow.input.trim() ||
    flow.input.length > 12000 ||
    !Array.isArray(flow.commands) ||
    flow.commands.length < 2 ||
    flow.commands.length > 5 ||
    !flow.commands.every((c) => operations.includes(c)) ||
    !Number.isInteger(flow.faultAt) ||
    flow.faultAt < 0 ||
    flow.faultAt > flow.commands.length
  )
    throw new Fault(
      "Provide input and two to five registered steps. Choose a valid failure position.",
    );
  const start = Date.now();
  const steps: Trace[] = [];
  let value = flow.input;
  const demo = flow.faultAt > 0;
  for (const [i, cmd] of flow.commands.entries()) {
    const job: Job = (value.length <= 60000 && builtin(cmd, value)) || {
      name: cmd,
      idempotent: true,
      run: () => {
        throw new Fault(
          "Use a compatible input under 60,000 characters for this step.",
        );
      },
    };
    const step = await execute(i + 1 === flow.faultAt ? withFault(job) : job, {
      guard,
      demo: i + 1 === flow.faultAt,
    });
    steps.push(step);
    if (step.verdict === "failed" || step.verdict === "inconclusive") break;
    value = step.answer;
  }
  const last = steps.at(-1)!;
  const stopped = last.verdict === "failed" || last.verdict === "inconclusive";
  const verified = steps.every((s) => s.verdict === "verified");
  const attempts = steps.flatMap((s, i) =>
    s.attempts.map((a) => ({ ...a, name: "Step " + (i + 1) + " · " + a.name })),
  );
  return {
    id: crypto.randomUUID(),
    time: new Date().toISOString(),
    name: "Workflow",
    demo,
    guard,
    steps,
    attempts,
    flow: { input: flow.input, commands: flow.commands, faultAt: flow.faultAt },
    policy: guard ? "Adaptive" : "Standard",
    status: stopped
      ? "failed_workflow"
      : attempts.length > steps.length
        ? "recovered_via_retry"
        : "succeeded_first_attempt",
    answer: stopped ? "" : value,
    elapsed: Date.now() - start,
    verdict: stopped ? last.verdict : verified ? "verified" : "unverified",
    reason: stopped
      ? "Stopped at step " + steps.length + ". " + last.reason
      : verified
        ? "Each step passed its own output check."
        : "At least one step has no independent output check. Review the result.",
  };
}
