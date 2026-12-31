import { execute, Fault, type Job } from "./runtime.ts";
import { builtin } from "./tools.ts";
import { scenario, benchmark, outageIndex, streamIndex } from "./scenarios.ts";
import { withFault, runFlow, type Flow } from "./workflows.ts";
import { compareModelOutages } from "./model-policy.ts";
import { simulateReply } from "./model-stream.ts";
import type { Progress } from "./live.ts";

const greeting =
  /^(?:hi+|he+y+|hel+o+|yo+|namaste|hola)(?: (?:shar|bro|bhai))?[?!. ]*$/i;
export function isGreeting(text: string) {
  return greeting.test(text.trim());
}

// Only exact help commands or a disconnected greeting can open the local guide.
// A connected greeting must still reach the user's review step.
export function localTool(
  prompt: string,
  file = "",
  filename = "",
  connected = false,
): Job | null {
  if (
    !file &&
    !filename &&
    (/^(?:help|what is shar|what can (?:shar|you) do)[?!. ]*$/i.test(
      prompt.trim(),
    ) ||
      (!connected && isGreeting(prompt)))
  ) {
    return {
      name: "SHAR guide",
      idempotent: true,
      run: () =>
        [
          (isGreeting(prompt) ? "Hello! " : "") +
            "SHAR is a self-healing agent runtime. This guide runs on your device.",
          "Try “Calculate 18% of 12500” or drop a CSV file into the workspace. Open Recovery and inject one failure to see the retry and its result.",
          "For a conversation or help writing code, connect Gemini in Settings. This guide uses no model.",
        ].join("\n\n"),
    };
  }
  return builtin(prompt, file, filename);
}

export async function runBuiltin(
  tool: Job,
  expected: string,
  inject: boolean,
  guard: boolean,
) {
  if (expected.length > 2000)
    throw new Fault("Use at most 2,000 characters for the expected output.");
  const check = expected.trim();
  const job = check
    ? {
        ...tool,
        check: [
          tool.check,
          "Output must also match your expected text after trimming outer whitespace.",
        ]
          .filter(Boolean)
          .join(" "),
        verify: (value: string) =>
          (!tool.verify || tool.verify(value) === true) &&
          value.trim() === check,
      }
    : tool;
  const result = await execute(inject ? withFault(job) : job, {
    guard,
    demo: inject,
  });
  return check ? { ...result, expected: check } : result;
}

type LocalRequest =
  | { action: "samples" | "benchmark" }
  | { action: "workflow"; flow: Flow; guard: boolean }
  | { action: "compare" | "demo"; id: number; guard: boolean }
  | {
      action: "task";
      tool: Job;
      expected: string;
      inject: boolean;
      guard: boolean;
    };

// No credential or transport is accepted by this dispatcher.
export async function runLocal(
  data: LocalRequest,
  signal: AbortSignal,
  emit: Progress = () => {},
) {
  signal.throwIfAborted();
  switch (data.action) {
    case "task":
      return runBuiltin(data.tool, data.expected, data.inject, data.guard);
    case "workflow":
      return runFlow(data.flow, data.guard);
    case "samples":
      return Promise.all(
        [1, 9, 4].map((id) => execute(scenario(id), { demo: true })),
      );
    case "benchmark":
      return benchmark();
    case "compare":
      return data.id === outageIndex
        ? compareModelOutages()
        : Promise.all(
            [{ single: true }, { guard: false }, { guard: true }].map((opts) =>
              execute(scenario(data.id), { ...opts, demo: true }),
            ),
          );
    case "demo":
      return data.id === streamIndex
        ? simulateReply(signal, emit)
        : execute(scenario(data.id), { guard: data.guard, demo: true });
  }
}
