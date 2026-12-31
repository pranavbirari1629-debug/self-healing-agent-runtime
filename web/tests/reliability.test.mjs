import { test } from "node:test";
import assert from "node:assert/strict";
import { POST } from "../app/api/run/route.ts";
import {
  testPayload,
  recordReply,
  interrupted,
  statusKey,
} from "../lib/shar/connection.ts";
import { runLocal, localTool } from "../lib/shar/local.ts";
import { readRun, STREAM_TYPE, streamRun } from "../lib/shar/live.ts";
import { outageIndex } from "../lib/shar/scenarios.ts";
import { presets } from "../lib/shar/workflows.ts";
import { models } from "../lib/shar/gemini.ts";
const model = "gemini-test",
  key = "unit-test-credential",
  fixed = testPayload(model, key);
const send = async (data = fixed, live = false) => {
  const res = await POST(
    new Request("https://example.test/api/run", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(live ? { accept: STREAM_TYPE } : {}),
      },
      body: JSON.stringify(data),
    }),
  );
  return live && res.ok ? readRun(res, () => {}) : res.json();
};
const ok = {
  candidates: [
    { finishReason: "STOP", content: { parts: [{ text: "READY" }] } },
  ],
};
const listing = (id) => ({
  name: "models/" + id,
  supportedGenerationMethods: ["generateContent"],
});
test("built-in and recovery operations work without any network", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", () => {
    throw Error("offline");
  });
  const exec = (data) => runLocal(data, new AbortController().signal);
  const task = {
    action: "task",
    tool: localTool("18% of 12,500"),
    expected: " 2250 ",
    inject: true,
    guard: false,
  };
  const r = await exec(task);
  assert.equal(r.answer, "2250");
  assert.equal(r.verdict, "verified");
  assert.equal(r.status, "recovered_via_retry");
  const mismatch = await exec({ ...task, inject: false, expected: "1" });
  assert.equal(mismatch.verdict, "failed");
  assert.equal(mismatch.attempts.length, 1);
  assert.equal(
    (await exec({ ...task, expected: "", inject: false })).verdict,
    "verified",
  );
  assert.equal(
    (await exec({ action: "workflow", flow: presets[1].flow, guard: false }))
      .verdict,
    "verified",
  );
  assert.equal((await exec({ action: "samples" })).length, 3);
  assert.equal(
    (await exec({ action: "compare", id: outageIndex }))[1].status,
    "recovered_via_fallback",
  );
  assert.equal((await exec({ action: "compare", id: 1 }))[1].answer, "24");
  assert.equal(
    (await exec({ action: "demo", id: 4 })).status,
    "failed_non_idempotent",
  );
  assert.equal((await exec({ action: "benchmark" })).length, 4);
  assert.equal(mock.mock.callCount(), 0);
});
test("cancelled local operation cannot start a step", async () => {
  let ran = false;
  await assert.rejects(
    runLocal(
      {
        action: "task",
        tool: {
          run() {
            ran = true;
          },
        },
      },
      AbortSignal.abort(),
    ),
    { name: "AbortError" },
  );
  assert.equal(ran, false);
});
test("a disconnected greeting opens an explicit guide, never mimics a model", async () => {
  for (const prompt of ["yoooooo", "hello!", "hey bro", "Namaste", "hi SHAR"]) {
    const result = await send({ action: "task", prompt });
    assert.equal(result.name, "SHAR guide");
    assert.match(result.answer, /no model/);
    assert.equal(localTool(prompt, "", "", true), null);
  }
  assert.equal(localTool("hello", "file content", "example.txt"), null);
  assert.equal(localTool("hello help me code"), null);
  assert.equal(
    (await send({ action: "task", prompt: "hello", mode: "gemini" }))
      .needsModel,
    true,
  );
});
for (const live of [true, false]) {
  test(
    "reply check uses one direct request with no user data, tools or backup, live=" +
      live,
    async (t) => {
      const mock = t.mock.method(globalThis, "fetch", async (url, opts) => {
        assert.equal(url.includes("streamGenerateContent"), live);
        assert(!url.includes(key));
        assert.equal(opts.headers["x-goog-api-key"], key);
        const data = JSON.parse(opts.body);
        assert(!data.tools);
        assert.deepEqual(data.contents, [
          {
            role: "user",
            parts: [{ text: "Reply with only the word READY." }],
          },
        ]);
        return live
          ? new Response("data: " + JSON.stringify(ok) + "\n\n", {
              headers: { "Content-Type": "text/event-stream" },
            })
          : Response.json(ok);
      });
      const r = await send(fixed, live);
      assert.equal(r.answer, "READY");
      assert.equal(r.verdict, "unverified");
      const statuses = recordReply({}, r, live);
      assert(statuses[statusKey(model, live)].received);
      assert(!statuses[statusKey(model, !live)]);
      assert(!JSON.stringify(statuses).includes("READY"));
      assert.equal(mock.mock.callCount(), 1);
    },
  );
}
test("an outage on the test request never triggers a second call", async (t) => {
  const mock = t.mock.method(
    globalThis,
    "fetch",
    async () => new Response(null, { status: 503 }),
  );
  const trace = await send(fixed, true);
  assert.equal(trace.status, "failed_provider_unavailable");
  assert.equal(mock.mock.callCount(), 1);
  assert(!recordReply({}, trace, true)[statusKey(model, true)].received);
});
test("the backup's success never masks primary failure and an interruption clears success", async (t) => {
  let n = 0;
  t.mock.method(globalThis, "fetch", async () =>
    ++n === 1 ? new Response(null, { status: 503 }) : Response.json(ok),
  );
  const backup = "gemini-backup";
  const trace = await send({ ...fixed, allowBackup: true, backup });
  const statuses = recordReply({}, trace, false);
  assert.equal(statuses[statusKey(model, false)].received, false);
  assert.equal(statuses[statusKey(backup, false)].received, true);
  assert.deepEqual(recordReply({}, { ...trace, demo: true }, false), {});
  assert.equal(
    interrupted(statuses, backup, false, "Interrupted")[
      statusKey(backup, false)
    ].received,
    false,
  );
});
test("load all supported text models, handle malformed entries and encode opaque tokens", async (t) => {
  const urls = [];
  t.mock.method(globalThis, "fetch", async (url) => {
    urls.push(url);
    return urls.length === 1
      ? Response.json({
          models: [listing("gemini-test-IMAGE"), null, {}, listing(model)],
          nextPageToken: "x&more=/?",
        })
      : Response.json({
          models: [listing("gemini-2.5-flash"), listing(model)],
        });
  });
  assert.deepEqual(await models(key), ["gemini-2.5-flash", model]);
  const url = new URL(urls[1]);
  assert.equal(url.searchParams.get("pageToken"), "x&more=/?");
  assert(!url.searchParams.has("more"));
  assert.equal(urls.length, 2);
});
test("provider pagination loop is bounded", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () =>
    Response.json({ models: [], nextPageToken: "loop" }),
  );
  await assert.rejects(models(key), /incomplete model list/);
  assert.equal(mock.mock.callCount(), 2);
});
for (const [reason, pattern] of [
  ["API_KEY_INVALID", /rejected this key/],
  ["API_KEY_HTTP_REFERRER_BLOCKED", /restrictions/],
  ["SERVICE_DISABLED", /disabled/],
]) {
  test(
    reason + " has safe guidance without returning upstream text",
    async (t) => {
      t.mock.method(globalThis, "fetch", async () =>
        Response.json(
          {
            error: {
              details: [null, { reason, metadata: { key } }],
              message: key,
            },
          },
          { status: 400 },
        ),
      );
      const r = await send();
      assert.equal(r.status, "failed_provider_access");
      assert.match(r.attempts[0].error, pattern);
      const discovery = await send({ action: "models", key });
      assert.match(discovery.error, pattern);
      assert(!JSON.stringify([r, discovery]).includes(key));
    },
  );
}
test("structured provider wait interval overrides shorter header, prevents backup", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () =>
    Response.json(
      { error: { details: [{ retryDelay: "12.2s" }] } },
      { status: 503, headers: { "Retry-After": "5" } },
    ),
  );
  const trace = await send(
    { ...fixed, backup: "gemini-other", allowBackup: true },
    true,
  );
  assert.equal(mock.mock.callCount(), 1);
  assert.equal(
    recordReply({}, trace, true, 100)[statusKey(model, true)].waitUntil,
    13100,
  );
});
for (const [body, re] of [
  [{ promptFeedback: { blockReason: "SAFETY" } }, /filtered this prompt/],
  [{ candidates: [{ finishReason: "MAX_TOKENS" }] }, /output limit/],
  [{ candidates: [{ finishReason: "SAFETY" }] }, /filtered the response/],
  [
    {
      candidates: [
        {
          finishReason: "STOP",
          content: { parts: [{ text: { value: key } }] },
        },
      ],
    },
    /unreadable/,
  ],
]) {
  test("safe status for " + re, async (t) => {
    t.mock.method(globalThis, "fetch", async () => Response.json(body));
    const trace = await send();
    assert.equal(trace.status, "failed_provider_response");
    assert.match(trace.attempts[0].error, re);
    assert(!JSON.stringify(trace).includes(key));
    assert.equal(trace.answer, "");
  });
}
test("blank keep-alive carries no draft or completion and ends with the stream", async (t) => {
  t.mock.timers.enable({ apis: ["setInterval"] });
  const pending = Promise.withResolvers();
  const res = streamRun(
    new Request("https://example.test"),
    async () => pending.promise,
  );
  const reader = res.body.getReader();
  t.mock.timers.tick(8001);
  assert.equal(new TextDecoder().decode((await reader.read()).value), "\n");
  pending.resolve({
    id: "ok",
    attempts: [],
    answer: "finished",
    status: "succeeded_first_attempt",
  });
  assert.equal(
    JSON.parse(new TextDecoder().decode((await reader.read()).value)).type,
    "result",
  );
  assert((await reader.read()).done);
  t.mock.timers.tick(16000);
});
import { isSavedRun, storeRuns, historyKey } from "../lib/shar/history.ts";
test("a corrupt nested tool trace cannot crash a history view", async () => {
  const r = {
    ...(await runLocal(
      { action: "workflow", flow: presets[1].flow, guard: false },
      new AbortController().signal,
    )),
    task: "workflow",
  };
  assert(isSavedRun(r));
  for (const changes of [
    { steps: [{ name: "bad", verdict: "verified" }] },
    { steps: false },
    { filename: {} },
    { flow: null },
    { attempts: [null] },
    { time: "never" },
  ])
    assert(!isSavedRun({ ...r, ...changes }));
});
test("quota skips oversized entries while preserving the others and allowing clear", () => {
  let stored = "";
  const target = {
    setItem(k, v) {
      assert.equal(k, historyKey);
      if (v.length > 80) throw new DOMException("full", "QuotaExceededError");
      stored = v;
    },
    removeItem() {
      stored = "";
    },
  };
  const small = [{ id: "new" }, { id: "old" }];
  const list = [small[0], { id: "X".repeat(100) }, small[1]];
  assert.equal(storeRuns(target, list), false);
  assert.deepEqual(JSON.parse(stored), small);
  assert.equal(list.length, 3);
  assert(storeRuns(target, []));
  assert.equal(stored, "");
});
test("log analysis keeps source line numbers through empty lines", () => {
  const value = localTool(
    "Analyze logs",
    "INFO ready\r\n\r\nERROR invalid input",
  ).run();
  assert.match(value, /2 nonempty/);
  assert.match(value, /3   ERROR/);
});
test("Fahrenheit conversion preserves absolute zero and rejects temperatures below it", () => {
  assert.equal(localTool("-459.67 F to K").run(), "0 K");
  assert.throws(() => localTool("-459.68 F to K").run(), /below absolute zero/);
});
