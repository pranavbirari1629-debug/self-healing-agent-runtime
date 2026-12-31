import { execute, Fault } from "./runtime.ts";
import { lines, TURN_MS, type Progress } from "./live.ts";
type Part = {
  text?: string;
  thought?: boolean;
  functionCall?: { name: string; args?: { task?: unknown }; id?: string };
};
export function blockedPrompt() {
  return new Fault(
    "Gemini filtered this prompt. Review the input before submitting another request.",
    "permanent",
    { kind: "response" },
  );
}
export type GoogleResponse = {
  nextPageToken?: string;
  promptFeedback?: { blockReason?: string };
  models?: { name: string; supportedGenerationMethods?: string[] }[];
  candidates?: { finishReason: string; content?: { parts?: Part[] } }[];
};
// Gemini uses data-only SSE events. Accumulate the original parts on the
// server for tool continuation. Only visible text can become a draft.
export async function readGeneration(
  body: ReadableStream<Uint8Array>,
  emit: Progress,
): Promise<GoogleResponse> {
  const parts: Part[] = [];
  let finishReason = "",
    payload = "",
    visible = 0,
    called = false;
  function dispatch() {
    const data = payload.trim();
    payload = "";
    if (!data || data === "[DONE]") return;
    const chunk = JSON.parse(data);
    if (chunk?.promptFeedback?.blockReason) throw blockedPrompt();
    if (chunk?.error) throw new SyntaxError();
    const value = chunk?.candidates?.[0];
    if (!value) return; // e.g. usage metadata
    const incoming = value.content?.parts ?? [];
    if (!Array.isArray(incoming) || parts.length + incoming.length > 30000)
      throw new SyntaxError();
    if (finishReason && (incoming.length || value.finishReason))
      throw new SyntaxError();
    if (
      value.finishReason &&
      value.finishReason !== "FINISH_REASON_UNSPECIFIED"
    )
      finishReason = value.finishReason;
    if (incoming.some((p) => p?.functionCall)) called = true;
    for (const part of incoming) {
      if (
        !part ||
        typeof part !== "object" ||
        (part.text !== undefined && typeof part.text !== "string")
      )
        throw new SyntaxError();
      parts.push(part);
      if (
        !called &&
        !part.thought &&
        part.text &&
        (!finishReason || finishReason === "STOP")
      ) {
        visible += part.text.length;
        if (visible > 140000) throw new SyntaxError();
        emit({ type: "text", delta: part.text });
      }
    }
  }
  for await (const line of lines(body)) {
    if (line === "") dispatch();
    else if (line.startsWith("data:"))
      payload += line.slice(5).trimStart() + "\n";
  }
  dispatch();
  if (!finishReason)
    throw new Fault("The Gemini stream ended before completion.", "transient", {
      kind: "network",
    });
  return { candidates: [{ finishReason, content: { parts } }] };
}
// Replay a deterministic slow response through the production SSE reader.
// The simulation has no credential, remote fetch or access to the user's input.
export async function simulateReply(signal: AbortSignal, emit: Progress) {
  const name = "Streaming reply";
  return execute(
    {
      name,
      idempotent: true,
      retries: 0,
      run: async () => {
        emit({
          type: "request",
          model: "Simulated model",
          turn: 1,
          limit: TURN_MS,
        });
        const fragments = [
          "SHAR detects a failure, ",
          "checks whether it is safe to repeat the action, ",
          "and selects a recovery path.\n\n",
          "After recovery, ",
          "it checks the result when a verifier is available. ",
          "If a retry could duplicate an action, ",
          "SHAR stops instead.",
        ];
        const encoder = new TextEncoder();
        let i = 0;
        const body = new ReadableStream<Uint8Array>({
          async pull(controller) {
            await new Promise((resolve) => setTimeout(resolve, 600));
            if (signal.aborted) {
              controller.close();
              return;
            }
            const text = fragments[i++];
            const end = i === fragments.length;
            const chunk = {
              candidates: [
                {
                  content: { parts: [{ text }] },
                  ...(end ? { finishReason: "STOP" } : {}),
                },
              ],
            };
            controller.enqueue(
              encoder.encode("data: " + JSON.stringify(chunk) + "\n\n"),
            );
            if (end) controller.close();
          },
        });
        const reply = await readGeneration(body, emit);
        return reply.candidates![0].content!.parts!.map((p) => p.text).join("");
      },
    },
    { demo: true },
  );
}
