import type { Trace } from "./runtime.ts";

export const STREAM_TYPE = "application/x-ndjson";
export const TURN_MS = 45_000;
export type Update =
  | { type: "request"; model: string; turn: number; limit: number }
  | { type: "tool"; name: string }
  | { type: "text"; delta: string };
export type Progress = (event: Update) => void;
type Frame =
  | Update
  | { type: "result"; trace: Trace }
  | { type: "failure"; message: string };

// Transport may split a Unicode character or deliver many frames together.
// A truncated final record is not a completed response.
export async function* lines(
  body: ReadableStream<Uint8Array>,
  maxBytes = 4_000_000,
) {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let pending = "",
    size = 0,
    done = false;
  try {
    while (!done) {
      const chunk = await reader.read();
      done = chunk.done;
      size += chunk.value?.byteLength ?? 0;
      if (size > maxBytes) throw new SyntaxError("Response exceeds limit.");
      pending += decoder.decode(chunk.value, { stream: !done });
      const records = pending.split("\n");
      pending = records.pop()!;
      for (const line of records) yield line.replace(/\r$/, "");
    }
    if (pending.trim()) yield pending.replace(/\r$/, "");
  } finally {
    if (!done) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

// A disconnect stops later planner and fallback requests. Never forward an
// upstream response, raw exception or request headers through this stream.
export function streamRun(
  request: Request,
  run: (signal: AbortSignal, emit: Progress) => Promise<Trace>,
) {
  const stop = new AbortController();
  const abort = () => stop.abort();
  if (request.signal.aborted) abort();
  else request.signal.addEventListener("abort", abort, { once: true });
  const encoder = new TextEncoder();
  let cancelled = false;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      function send(event: Frame) {
        if (!cancelled && !stop.signal.aborted)
          controller.enqueue(encoder.encode(JSON.stringify(event) + "\n"));
      }
      // Keep idle proxies from closing the response while Google is thinking.
      // Blank lines are ignored by the frame reader and never imply progress.
      const heartbeat = setInterval(() => {
        if (!cancelled && !stop.signal.aborted)
          controller.enqueue(encoder.encode("\n"));
      }, 8000);
      void (async () => {
        try {
          if (stop.signal.aborted) return;
          const trace = await run(stop.signal, send);
          send({ type: "result", trace });
        } catch {
          send({
            type: "failure",
            message:
              "The model request could not start. Check your model and connection.",
          });
        } finally {
          clearInterval(heartbeat);
          request.signal.removeEventListener("abort", abort);
          if (!cancelled) controller.close();
        }
      })();
    },
    cancel() {
      cancelled = true;
      abort();
    },
  });
  return new Response(body, {
    headers: {
      "Content-Type": STREAM_TYPE + "; charset=utf-8",
      "Cache-Control": "no-store, no-transform",
      "X-Content-Type-Options": "nosniff",
    },
  });
}

export async function readRun(
  response: Response,
  emit: Progress,
): Promise<Trace> {
  if (!response.body) throw new TypeError("Missing response.");
  let trace: Trace | undefined;
  for await (const line of lines(response.body, 6_000_000)) {
    if (!line.trim()) continue;
    const event = JSON.parse(line) as Frame;
    if (trace) throw new SyntaxError();
    switch (event.type) {
      case "request":
        if (
          typeof event.model !== "string" ||
          !Number.isInteger(event.turn) ||
          !Number.isFinite(event.limit)
        )
          throw new SyntaxError();
        emit(event);
        break;
      case "tool":
        if (typeof event.name !== "string") throw new SyntaxError();
        emit(event);
        break;
      case "text":
        if (typeof event.delta !== "string") throw new SyntaxError();
        emit(event);
        break;
      case "result":
        if (
          !event.trace?.id ||
          typeof event.trace.status !== "string" ||
          !Array.isArray(event.trace.attempts) ||
          typeof event.trace.answer !== "string"
        )
          throw new SyntaxError();
        trace = event.trace;
        break;
      case "failure":
        throw new Error(event.message);
      default:
        throw new SyntaxError();
    }
  }
  if (!trace) throw new TypeError("The response ended early.");
  return trace;
}

export type LiveState = {
  model: string;
  started: number;
  limit: number;
  turn: number;
  tool?: string;
  draft: string;
};

export function advance(
  previous: LiveState,
  event: Update,
  now: number,
): LiveState {
  switch (event.type) {
    case "request":
      return {
        model: event.model,
        started: now,
        limit: event.limit,
        turn: event.turn,
        draft: "",
      };
    case "tool":
      return { ...previous, tool: event.name, draft: "" };
    case "text":
      return { ...previous, draft: previous.draft + event.delta };
  }
}
