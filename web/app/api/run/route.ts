import { Fault } from "../../../lib/shar/runtime.ts";
import { streamIndex } from "../../../lib/shar/scenarios.ts";
import { localTool, runLocal, runBuiltin } from "../../../lib/shar/local.ts";
import { runGemini, models } from "../../../lib/shar/gemini.ts";
import { simulateReply } from "../../../lib/shar/model-stream.ts";
import { streamRun, STREAM_TYPE } from "../../../lib/shar/live.ts";
const json = (data: unknown, status = 200) =>
  Response.json(data, { status, headers: { "Cache-Control": "no-store" } });
export function GET() {
  return json({ ready: true, engine: "SHAR Web" });
}
export async function POST(req: Request) {
  if (
    req.headers.get("content-type")?.split(";")[0] !== "application/json" ||
    req.headers.get("sec-fetch-site") === "cross-site"
  )
    return json({ error: "Invalid request type." }, 400);
  try {
    if (Number(req.headers.get("content-length")) > 300000)
      return json({ error: "Request too large." }, 413);
    const reader = req.body?.getReader();
    if (!reader) return json({ error: "Missing request body." }, 400);
    const decoder = new TextDecoder("utf-8", { fatal: true });
    let raw = "",
      size = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.length;
      if (size > 300000) {
        await reader.cancel();
        return json({ error: "Request too large." }, 413);
      }
      raw += decoder.decode(value, { stream: true });
    }
    raw += decoder.decode();
    const data = JSON.parse(raw);
    const {
      action,
      prompt = "",
      file = "",
      filename = "",
      mode = "auto",
      guard = false,
      inject = false,
      expected = "",
      model = "",
      backup = "",
      quick = false,
      key = "",
    } = data;
    if (
      ![action, prompt, file, filename, mode, model, key].every(
        (v) => typeof v === "string",
      ) ||
      typeof quick !== "boolean" ||
      typeof guard !== "boolean" ||
      typeof inject !== "boolean" ||
      typeof expected !== "string" ||
      expected.length > 2000 ||
      key.length > 256 ||
      model.length > 110 ||
      typeof backup !== "string" ||
      backup.length > 110 ||
      filename.length > 300 ||
      prompt.length > 12000 ||
      file.length > 60000
    )
      throw new Fault(
        "Check the request. Maximum 12,000 prompt characters and 60,000 attachment characters.",
      );
    if (action === "models")
      return json({ models: await models(key, req.signal) });
    if (
      action === "demo" &&
      data.id === streamIndex &&
      req.headers.get("accept") === STREAM_TYPE
    )
      return streamRun(req, simulateReply);
    if (
      ["workflow", "demo", "samples", "compare", "benchmark"].includes(action)
    )
      return json(await runLocal({ ...data, guard }, req.signal));
    if (
      action !== "task" ||
      !prompt.trim() ||
      !["auto", "tools", "gemini"].includes(mode)
    )
      throw new Fault("Enter a task and select a valid mode.");
    if (key && [file, prompt, filename, expected].some((v) => v.includes(key)))
      throw new Fault("Remove your key from the input.");
    const tool =
      mode === "gemini" ? null : localTool(prompt, file, filename, !!key);
    if (!tool) {
      if (expected.trim())
        throw new Fault(
          "An expected output requires a built-in tool. Remove this check to use a model.",
        );
      if (inject)
        throw new Fault(
          "Failure injection requires a built-in tool. Disable it or choose a tool example.",
        );
      if (mode === "tools" || !key)
        return json(
          {
            error:
              "This task needs a language model or an unsupported action. Connect Gemini for writing, explanations and code, or choose a built-in tool.",
            needsModel: true,
          },
          422,
        );
      if (backup && data.allowBackup !== true)
        throw new Fault("The backup call needs explicit approval.");
      if (req.headers.get("accept") === STREAM_TYPE)
        return streamRun(req, (signal, emit) =>
          runGemini(
            prompt,
            file,
            key,
            model,
            mode === "auto",
            guard,
            backup,
            signal,
            emit,
            quick,
          ),
        );
      return json(
        await runGemini(
          prompt,
          file,
          key,
          model,
          mode === "auto",
          guard,
          backup,
          req.signal,
          undefined,
          quick,
        ),
      );
    }
    return json(await runBuiltin(tool, expected, inject, guard));
  } catch (e) {
    return json(
      {
        error:
          e instanceof Fault
            ? e.message
            : "Could not process this request. Check its format and try again.",
      },
      400,
    );
  }
}
