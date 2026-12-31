import type { Trace } from "./runtime.ts";
export type ReplyStatus = {
  received: boolean;
  message: string;
  time: number;
  waitUntil?: number;
};
export type StatusMap = Record<string, ReplyStatus>;
export function statusKey(model: string, live: boolean) {
  return model + (live ? "/stream" : "/single");
}
export function testPayload(model: string, key: string) {
  return {
    action: "task",
    mode: "gemini",
    model,
    key,
    quick: true,
    backup: "",
    allowBackup: false,
    prompt: "Reply with only the word READY.",
  };
}
// Scope results to this tab's current credential, model and transport.
// A backup never marks the primary as working. Keep no output or prompt.
export function recordReply(
  previous: StatusMap,
  trace: Trace,
  live: boolean,
  now = Date.now(),
) {
  const next = { ...previous };
  if (trace.demo) return next;
  for (const attempt of trace.attempts) {
    const received =
      !attempt.error &&
      attempt.name === (trace.answeredBy ?? trace.name) &&
      trace.answer.trim().length > 0;
    const wait = attempt.provider?.retryAfterSeconds;
    const message = received
      ? "Reply received in " + (attempt.ms / 1000).toFixed(1) + " s"
      : attempt.error || "The request finished without a usable answer.";
    next[statusKey(attempt.name, live)] = {
      received,
      message,
      time: now,
      waitUntil: wait ? now + wait * 1000 : undefined,
    };
  }
  return next;
}
export function interrupted(
  previous: StatusMap,
  model: string,
  live: boolean,
  message: string,
) {
  return {
    ...previous,
    [statusKey(model, live)]: { received: false, message, time: Date.now() },
  };
}
