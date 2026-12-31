import assert from "node:assert/strict";
import { test } from "node:test";
import { POST } from "../app/api/run/route.ts";
import { readRun, STREAM_TYPE, TURN_MS, advance } from "../lib/shar/live.ts";
import { streamIndex } from "../lib/shar/scenarios.ts";
const base = {
  action: "task",
  prompt: "Explain recursion",
  model: "gemini-4-helium",
  key: "test-key",
  mode: "auto",
};
const backup = { allowBackup: true, backup: "gemini-backup" };
const run = (data = {}, signal) =>
  POST(
    new Request("https://example.test/api/run", {
      method: "POST",
      headers: { "content-type": "application/json", accept: STREAM_TYPE },
      signal,
      body: JSON.stringify({ ...base, ...data }),
    }),
  );
const frame = (parts, finishReason) =>
  "data: " +
  JSON.stringify({ candidates: [{ content: { parts }, finishReason }] }) +
  "\r\n\r\n";
const end = frame([{ text: " done" }], "STOP");
const sse = (body) =>
  new Response(body, {
    headers: { "Content-Type": "text/event-stream; charset=utf-8" },
  });
const failure = () => new Response("private details", { status: 503 });
const encoder = new TextEncoder();
const bytes = (s) => encoder.encode(s);
const all = async (data = {}, signal) => {
  const events = [];
  const response = await run(data, signal);
  assert.equal(response.status, 200);
  assert(response.headers.get("content-type").includes(STREAM_TYPE));
  const trace = await readRun(response, (e) => events.push(e));
  return { events, trace };
};
test(
  "public text streams before completion, with thought parts and signatures stripped",
  { timeout: 3000 },
  async (t) => {
    let provider;
    const seen = Promise.withResolvers();
    const stream = new ReadableStream({
      start(c) {
        provider = c;
      },
    });
    const mock = t.mock.method(globalThis, "fetch", async (url, opts) => {
      assert.match(url, /:streamGenerateContent\?alt=sse$/);
      assert(!url.includes(base.key));
      assert.equal(opts.headers["x-goog-api-key"], base.key);
      return sse(stream);
    });
    const response = await run();
    const events = [];
    const completed = readRun(response, (e) => {
      events.push(e);
      if (e.type === "text") seen.resolve(e.delta);
    });
    const message = bytes(
      ": heartbeat\r\n\r\n" +
        frame([
          { thought: true, text: "private reason" },
          { text: "नमस्कार 👋", thoughtSignature: "sensitive-signature" },
        ]),
    );
    for (const octet of message) provider.enqueue(new Uint8Array([octet]));
    assert.equal(await seen.promise, "नमस्कार 👋");
    provider.enqueue(bytes(end + 'data: {"usageMetadata":{}}\n\n'));
    provider.close();
    const trace = await completed;
    assert.equal(trace.answer, "नमस्कार 👋 done");
    assert.equal(trace.verdict, "unverified");
    assert.equal(mock.mock.callCount(), 1);
    assert.deepEqual(events[0], {
      type: "request",
      model: base.model,
      turn: 1,
      limit: TURN_MS,
    });
    assert.doesNotMatch(
      JSON.stringify([events, trace]),
      /private reason|test-key|sensitive-signature/,
    );
  },
);
test("after a streamed tool request show the next turn with an empty preview", async (t) => {
  let n = 0;
  t.mock.method(globalThis, "fetch", async (_, opts) => {
    if (++n === 1)
      return sse(
        frame(
          [
            {
              functionCall: {
                name: "compute",
                args: { task: "2+3" },
                id: "math",
              },
              thoughtSignature: "sig-xyz",
            },
          ],
          "STOP",
        ),
      );
    const { contents } = JSON.parse(opts.body);
    assert.equal(contents[1].parts[0].thoughtSignature, "sig-xyz");
    assert.equal(contents[2].parts[0].functionResponse.response.result, "5");
    return sse(frame([{ text: "Five" }], "STOP"));
  });
  const { events, trace } = await all();
  assert.equal(trace.answer, "Five");
  assert.equal(trace.steps.length, 1);
  assert.equal(n, 2);
  assert.deepEqual(
    events.map((e) => e.type),
    ["request", "tool", "request", "text"],
  );
  assert.equal(events[2].turn, 2);
  assert(!JSON.stringify([events, trace]).includes("sig-xyz"));
  const state = events.reduce((s, e) => advance(s, e, 20), { draft: "stale" });
  assert.equal(state.draft, "Five");
  assert.equal(state.tool, undefined);
});
test("one approved fallback switches the visible model", async (t) => {
  let n = 0;
  t.mock.method(globalThis, "fetch", async () =>
    ++n === 1 ? failure() : sse(end),
  );
  const { events, trace } = await all(backup);
  assert.equal(trace.answeredBy, backup.backup);
  assert.equal(n, 2);
  assert.deepEqual(
    events.filter((e) => e.type === "request").map((e) => e.model),
    [base.model, backup.backup],
  );
  assert.equal(trace.status, "recovered_via_fallback");
  assert(!JSON.stringify([events, trace]).includes("private details"));
});
for (const [name, reply] of [
  ["truncated", frame([{ text: "partial" }])],
  ["malformed", frame([{ text: "partial" }]) + "data: {bad json}\n\n"],
  [
    "in-stream error",
    frame([{ text: "partial" }]) +
      'data: {"error":{"message":"secret cause"}}\n\n',
  ],
  ["incomplete output", frame([{ text: "partial" }], "MAX_TOKENS")],
  ["blocked generation", frame([{ text: "partial" }], "SAFETY")],
  ["empty stream", ""],
])
  test(
    name + " cannot yield a finished answer or a paid fallback",
    async (t) => {
      const mock = t.mock.method(globalThis, "fetch", async () => sse(reply));
      const { events, trace } = await all(backup);
      assert.equal(trace.answer, "");
      assert.equal(trace.verdict, "failed");
      assert(trace.status.startsWith("failed_provider_"));
      assert(!JSON.stringify([events, trace]).includes("secret cause"));
      assert.equal(mock.mock.callCount(), 1);
    },
  );
test(
  "cancelling a response aborts the outstanding request and prevents failover",
  { timeout: 2000 },
  async (t) => {
    let signal;
    const called = Promise.withResolvers();
    const mock = t.mock.method(globalThis, "fetch", async (_, opts) => {
      signal = opts.signal;
      called.resolve();
      return new Promise((resolve) =>
        signal.addEventListener("abort", () => resolve(failure()), {
          once: true,
        }),
      );
    });
    const response = await run(backup);
    const reader = response.body.getReader();
    await reader.read();
    await called.promise;
    await reader.cancel();
    assert(signal.aborted);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(mock.mock.callCount(), 1);
  },
);
test("non-stream JSON response is accepted without sending the same prompt twice", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () =>
    Response.json({
      candidates: [
        { content: { parts: [{ text: "JSON answer" }] }, finishReason: "STOP" },
      ],
    }),
  );
  assert.equal((await all()).trace.answer, "JSON answer");
  assert.equal(mock.mock.callCount(), 1);
});
test("quick replies skip tools, keep selected model and avoid unsupported thinking controls", async (t) => {
  const calls = [];
  t.mock.method(globalThis, "fetch", async (url, opts) => {
    calls.push([url, JSON.parse(opts.body)]);
    return sse(end);
  });
  await all({ quick: true });
  await all({ quick: true, model: "gemini-3.8-flash" });
  await all({ quick: false, model: "gemini-3.8-flash" });
  assert(calls[0][0].includes(base.model));
  assert(!calls[0][1].tools);
  assert(!calls[0][1].generationConfig.thinkingConfig);
  assert.equal(
    calls[1][1].generationConfig.thinkingConfig.thinkingLevel,
    "LOW",
  );
  assert(!calls[2][1].generationConfig.thinkingConfig);
  assert(calls[2][1].tools);
  assert.equal((await run({ quick: "yes" })).status, 400);
  assert.equal(calls.length, 3);
});
test("a lost connection to SHAR never finalizes partial output", async () => {
  const draft = JSON.stringify({ type: "text", delta: "incomplete" }) + "\n";
  await assert.rejects(
    readRun(new Response(draft), () => {}),
    TypeError,
  );
  await assert.rejects(
    readRun(new Response(draft + '{"type":"result","trace":{} }\n'), () => {}),
    SyntaxError,
  );
});
test("server keeps ordinary tools on the JSON path, with no model request", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => failure());
  const res = await run({ prompt: "4*4", key: "" });
  assert.equal((await res.json()).answer, "16");
  assert.equal(mock.mock.callCount(), 0);
});
test(
  "streaming lab runs entirely offline and has a real terminal frame",
  { timeout: 10000 },
  async (t) => {
    const mock = t.mock.method(globalThis, "fetch", async () => failure());
    const { events, trace } = await all({
      action: "demo",
      id: streamIndex,
      key: "",
    });
    assert.equal(mock.mock.callCount(), 0);
    assert.equal(trace.demo, true);
    assert.equal(trace.name, "Streaming reply");
    assert.equal(
      trace.answer,
      events
        .filter((e) => e.type === "text")
        .map((e) => e.delta)
        .join(""),
    );
    assert(trace.answer.includes("SHAR stops instead"));
  },
);
