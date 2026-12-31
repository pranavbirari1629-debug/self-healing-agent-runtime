import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { builtin } from "../lib/shar/tools.ts";
import { benchmark } from "../lib/shar/scenarios.ts";
import { execute, Fault } from "../lib/shar/runtime.ts";
import { models, gemini } from "../lib/shar/gemini.ts";
test("matches 64 Python outcomes, verdicts, attempts", async () => {
  const reference = Object.values(
    JSON.parse(readFileSync("tests/python-reference.json")),
  );
  const report = await benchmark();
  assert.deepEqual(
    report.map((x) =>
      x.runs.map((r) => [r.status, r.verification, r.attempts]),
    ),
    reference,
  );
  assert.equal(report[2].memory.length, 8);
});
for (const [prompt, expected] of [
  ["What is 18% of 12500?", "2250"],
  ["12 + 4 * 5", "32"],
  ["-2^2", "-4"],
  ["sqrt(144) + 2^3", "20"],
  ["Convert 10 km to miles", "6.213711922373 mi"],
  ["100 C to F", "212 F"],
  ["60 min to hours", "1 h"],
  ["Sort and remove duplicates: beta, alpha, beta", "alpha, beta"],
  ["Average of 2, 4, 6", "Mean  ·  4"],
  ["Analyze: 12, 18, 24", /Median  ·  18/],
  ['Format JSON: {"ready":true}', /"ready": true/],
  ['CSV to JSON:\nname,score\n"Lee, A",95', /Lee, A/],
  ["Analyze CSV:\na,b\n1,2\n3,4", /Sum  ·  6/],
  ["Extract emails: test@example.com test@example.com", "test@example.com"],
  ["Summarize: This is a sentence. This is another.", /^• /],
  ["Count words: Hello world", /^2 words/],
])
  test(prompt, async () => {
    const r = await execute(builtin(prompt));
    if (typeof expected === "string") assert.equal(r.answer, expected);
    else assert.match(r.answer, expected);
  });
for (const p of [
  "1/0",
  "sqrt(-5)",
  "Format JSON: nope",
  "Analyze CSV: a,b\n1",
  "1 kg to h",
])
  test("reject " + p, async () =>
    assert.equal((await execute(builtin(p))).verdict, "failed"),
  );
test("no guessing, arbitrary code or external actions", () => {
  for (const p of [
    "buy a laptop",
    "write a poem",
    "delete all files",
    "process.exit()",
  ])
    assert.equal(builtin(p), null);
});
test("no duplicate requests after timeouts or non-idempotent failures", async () => {
  for (const kind of ["timeout", "transient"]) {
    const r = await execute({
      name: "test",
      run: () => {
        throw new Fault("timeout", kind);
      },
      idempotent: kind === "timeout",
    });
    assert.equal(r.attempts.length, 1);
  }
});
test("private model adapter handles metadata and output without echoing the credential", async (t) => {
  const secret = "test-key";
  t.mock.method(globalThis, "fetch", async (url, opt) => {
    assert(!url.includes(secret));
    assert.equal(opt.headers["x-goog-api-key"], secret);
    return Response.json(
      opt.method === "GET"
        ? {
            models: [
              {
                name: "models/gemini-test",
                supportedGenerationMethods: ["generateContent"],
              },
            ],
          }
        : {
            candidates: [
              {
                finishReason: "STOP",
                content: {
                  parts: [{ thought: true, text: "hidden" }, { text: "Hello" }],
                },
              },
            ],
          },
    );
  });
  const list = await models(secret);
  const r = await execute(gemini("test", "", secret, list[0]));
  assert.equal(r.answer, "Hello");
  assert(!JSON.stringify(r).includes(secret));
  assert.equal(r.verdict, "unverified");
});
test("agent executes only the allowlisted computation and carries provider context across turns", async (t) => {
  const requests = [];
  t.mock.method(globalThis, "fetch", async (url, opt) => {
    const input = JSON.parse(opt.body);
    requests.push(input);
    const parts =
      requests.length === 1
        ? [
            {
              functionCall: {
                name: "compute",
                args: { task: "Multiply 18 by 12" },
              },
              thoughtSignature: "opaque",
            },
          ]
        : [{ text: "The result is 216." }];
    return Response.json({
      candidates: [{ finishReason: "STOP", content: { parts } }],
    });
  });
  const steps = [];
  const r = await execute(gemini("test", "", "demo", "gemini-test", steps));
  assert.equal(steps[0].answer, "216");
  assert.equal(
    requests[1].contents.at(-1).parts[0].functionResponse.response.result,
    "216",
  );
  assert.equal(requests[1].contents[1].parts[0].thoughtSignature, "opaque");
  assert.equal(r.verdict, "unverified");
  assert(!JSON.stringify(r).includes("opaque"));
});
test("agent rejects an unregistered tool", async (t) => {
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({
      candidates: [
        {
          finishReason: "STOP",
          content: {
            parts: [{ functionCall: { name: "send", args: { task: "test" } } }],
          },
        },
      ],
    }),
  );
  const steps = [];
  const r = await execute(gemini("test", "", "demo", "gemini-test", steps));
  assert.equal(steps.length, 0);
  assert.equal(r.status, "failed_permanent");
});
test("auto mode leaves open-ended tasks for the model", () => {
  for (const query of [
    "Write a CSV parser",
    "Explain JSON formatting",
    "Create a budget for 2027",
    "Average class size in India in 2024",
  ])
    assert.equal(builtin(query), null);
});

import { POST } from "../app/api/run/route.ts";
import { runFlow, presets, operations } from "../lib/shar/workflows.ts";
import { labCases, scenario } from "../lib/shar/scenarios.ts";
const api = async (payload, headers = {}) =>
  POST(
    new Request("http://localhost/api/run", {
      method: "POST",
      headers: { "content-type": "application/json", ...headers },
      body: JSON.stringify(payload),
    }),
  );
test(
  "sample runs use fresh executions for each policy",
  { timeout: 5000 },
  async () => {
    const sample = await (await api({ action: "samples" })).json();
    assert.deepEqual(
      sample.map((r) => r.status),
      [
        "recovered_via_retry",
        "recovered_via_fallback",
        "failed_non_idempotent",
      ],
    );
    assert(sample.every((r) => r.demo));
    const results = await (await api({ action: "compare", id: 11 })).json();
    assert.deepEqual(
      results.map((r) => [r.policy, r.attempts.length, r.verdict]),
      [
        ["Single attempt", 1, "failed"],
        ["Standard", 3, "verified"],
        ["Adaptive", 2, "failed"],
      ],
    );
    assert.equal(new Set(results.map((r) => r.id)).size, 3);
  },
);
test("all lab cases execute, timeout stays blocked and benchmark remains fixed", async () => {
  for (let i = 0; i < labCases.length; i++) {
    const r = await execute(scenario(i), { simulation: true });
    assert.equal(r.name, labCases[i][0]);
    if (i === 16) assert.equal(r.status, "failed_timeout_unsafe");
  }
  assert.equal((await benchmark())[0].runs.length, 16);
});
test("every workflow operation resolves to a registered tool", () => {
  for (const command of operations)
    assert(builtin(command, "example"), command);
});
test("recovery repeats only the selected step", async () => {
  const r = await (
    await api({ action: "workflow", flow: presets[0].flow })
  ).json();
  assert.equal(r.status, "recovered_via_retry");
  assert.deepEqual(
    r.steps.map((s) => s.attempts.length),
    [1, 2],
  );
  assert.equal(r.verdict, "unverified");
  assert.equal(r.answer, "alex@example.org\nzoe@example.org");
});
test("steps take the previous value as data and retain their checks", async () => {
  const r = await runFlow(presets[1].flow, false);
  assert.equal(r.verdict, "verified");
  assert.equal(JSON.parse(r.answer)[0].City, "Pune");
  assert.match((await runFlow(presets[2].flow, false)).answer, /Count  ·  4/);
  const f = await runFlow({ ...presets[1].flow, input: "invalid" }, false);
  assert.equal(f.status, "failed_workflow");
  assert.equal(f.steps.length, 1);
  assert.equal(f.answer, "");
});
test("reject invalid workflow shapes and unregistered operations", async () => {
  const valid = presets[0].flow;
  for (const changes of [
    { commands: ["Format JSON"] },
    { commands: Array(6).fill("Count words") },
    { commands: ["Analyze CSV", "send email"] },
    { input: "  " },
    { faultAt: 3 },
    { faultAt: false },
    { input: "a".repeat(12001) },
  ]) {
    assert.equal(
      (await api({ action: "workflow", flow: { ...valid, ...changes } }))
        .status,
      400,
    );
  }
});
test("enforce body bytes independently of content-length and do not accept cross-site requests", async () => {
  assert.equal(
    (await api({ action: "task", prompt: "界".repeat(101000) })).status,
    413,
  );
  assert.equal(
    (await api({ action: "samples" }, { "sec-fetch-site": "cross-site" }))
      .status,
    400,
  );
  assert.equal((await api({ action: "demo", id: "1" })).status, 400);
});
test("built-ins, workflows and injected tasks never call the model", async (t) => {
  let calls = 0;
  t.mock.method(globalThis, "fetch", () => {
    calls++;
    throw Error();
  });
  const data = {
    action: "task",
    prompt: "Calculate 18% of 12,500",
    key: "dummy-key",
    mode: "auto",
  };
  const r = await (await api(data)).json();
  assert.equal(r.answer, "2250");
  assert.equal(
    (await api({ ...data, prompt: "write a poem", inject: true })).status,
    400,
  );
  assert.equal((await api({ ...data, prompt: "dummy-key" })).status, 400);
  assert.equal(
    (await api({ action: "workflow", flow: presets[1].flow })).status,
    200,
  );
  assert.equal(calls, 0);
});
test("quoted commas, UTF-8 markers, omitted values and table dimensions", async () => {
  const data = '\uFEFFPerson,Score\r\n"Lee, Ana",42\r\n,\r\n" Pranav ",18';
  const r = await execute(builtin("convert to JSON", data, "input.csv"));
  assert.equal(r.verdict, "verified");
  assert.deepEqual(
    JSON.parse(r.answer).map((x) => x.Person),
    ["Lee, Ana", "", " Pranav "],
  );
  const inspect = builtin("Analyze CSV", data);
  assert.equal((await execute(inspect)).verdict, "verified");
  assert(!inspect.verify("3 rows · 2 columns\n\nScore   /   1 missing"));
  assert.equal(
    (await execute(builtin("CSV to JSON", 'A,B\nbad"quote,c'))).verdict,
    "failed",
  );
});
test("a malformed table cannot amplify its headers into an oversized result", async () => {
  const r = await execute(
    builtin("CSV to JSON", "h".repeat(10000) + "\n1".repeat(1200)),
  );
  assert.equal(r.status, "failed_permanent");
  assert.match(r.attempts[0].error, /too large/);
});
test("JSON refuses lossy integer and nonfinite conversion", async () => {
  for (const text of ["9007199254740993", "1e400"])
    assert.equal(
      (await execute(builtin("Format JSON: " + text))).verdict,
      "failed",
    );
});
test("natural language marks, Marathi words, signed decimal sorting, and log analysis", async () => {
  for (const [input, expected] of [
    ["Count words: मराठी शब्द?", /^2 words/],
    ["Count characters: yes?", /4 characters/],
    ["Sort descending: -2, -4, 2.3, 2.11", "2.3, 2.11, -2, -4"],
    [
      "Analyze logs: INFO OK\nWARNING retry\nWARN retry\nERROR bad",
      /WARN  ·  2/,
    ],
  ]) {
    const r = await execute(builtin(input));
    if (typeof expected === "string") assert.equal(r.answer, expected);
    else assert.match(r.answer, expected);
  }
});
test("a backup cannot run after a spent budget", async () => {
  const job = scenario(9);
  job.budget = 0;
  const r = await execute(job, { simulation: true });
  assert.equal(r.status, "failed_budget_exceeded");
  assert.equal(r.attempts.length, 1);
});

test("exact output checks do not turn a failed verification into another execution", async () => {
  const task = {
    action: "task",
    prompt: "Calculate 18% of 12500",
    expected: " 2250 ",
  };
  const r = await (await api(task)).json();
  assert.equal(r.verdict, "verified");
  const wrong = await (
    await api({ ...task, expected: "2150", inject: true })
  ).json();
  assert.equal(wrong.status, "recovered_via_retry");
  assert.equal(wrong.verdict, "failed");
  assert.equal(wrong.attempts.length, 2);
  assert.equal(wrong.answer, "2250");
  assert.equal(wrong.expected, "2150");
  assert.equal((await api({ ...task, expected: 123 })).status, 400);
  assert.equal(
    (await api({ ...task, mode: "gemini", key: "dummy" })).status,
    400,
  );
});
test("malformed settings fail before the first invocation", async () => {
  let hits = 0;
  const j = {
    name: "test",
    idempotent: true,
    run: () => {
      hits++;
      return "a";
    },
  };
  for (const config of [
    { idempotent: "false" },
    { budget: NaN },
    { retries: 1.5 },
    { backoff: Infinity },
  ]) {
    await assert.rejects(execute({ ...j, ...config }), Fault);
  }
  j.fallback = j;
  await assert.rejects(execute(j), Fault);
  assert.equal(hits, 0);
});

// All upstream calls in this section use a simulated transport, including errors.
const chat = {
  action: "task",
  prompt: "Hello",
  key: "dummy-private-key",
  mode: "auto",
  model: "gemini-flash-latest",
};
const failover = { ...chat, backup: "gemini-backup", allowBackup: true };
const answer = (parts) =>
  Response.json({ candidates: [{ finishReason: "STOP", content: { parts } }] });
const outage = (status = 503, headers = {}) =>
  new Response("private upstream details " + chat.key, { status, headers });
test("a server failure has its own outcome, not a duplicate action", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => outage());
  const run = await (await api(chat)).json();
  assert.equal(mock.mock.callCount(), 1);
  assert.equal(run.status, "failed_provider_unavailable");
  assert.equal(run.attempts[0].provider.httpStatus, 503);
  assert.match(run.attempts[0].error, /HTTP 503/);
  assert(!JSON.stringify(run).includes(chat.key));
  assert(!JSON.stringify(run).includes("private upstream details"));
  assert.equal(
    (await (await api({ action: "demo", id: 4 })).json()).status,
    "failed_non_idempotent",
  );
});
test("the server requires explicit approval and a distinct model before failover", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => outage());
  for (const overrides of [
    { allowBackup: false },
    { allowBackup: "true" },
    { backup: chat.model },
    { backup: "other" },
  ]) {
    assert.equal((await api({ ...failover, ...overrides })).status, 400);
  }
  assert.equal(mock.mock.callCount(), 0);
});
for (const status of [500, 502, 503])
  test("one approved direct fallback on HTTP " + status, async (t) => {
    const calls = [];
    t.mock.method(globalThis, "fetch", async (url, opts) => {
      calls.push({ url, body: JSON.parse(opts.body) });
      return calls.length === 1 ? outage(status) : answer([{ text: "Hello!" }]);
    });
    const run = await (await api(failover)).json();
    assert.equal(calls.length, 2);
    assert(calls[0].body.tools);
    assert(!calls[1].body.tools);
    assert.match(calls[1].url, /gemini-backup:generateContent$/);
    assert.deepEqual(calls[1].body.contents, calls[0].body.contents);
    assert.equal(run.status, "recovered_via_fallback");
    assert.equal(run.answeredBy, failover.backup);
    assert.equal(run.answer, "Hello!");
    assert.equal(run.verdict, "unverified");
    assert.deepEqual(
      run.attempts.map((a) => a.action),
      ["Fallback", "Complete"],
    );
  });
test("a backup failure terminates and records both model names", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => outage());
  const r = await (await api(failover)).json();
  assert.equal(mock.mock.callCount(), 2);
  assert.equal(r.status, "failed_provider_unavailable");
  assert.equal(r.answer, "");
  assert.deepEqual(
    r.attempts.map((a) => a.name),
    [chat.model, failover.backup],
  );
});
for (const [status, kind] of [
  [400, "request"],
  [401, "access"],
  [403, "access"],
  [404, "model"],
  [408, "timeout"],
  [429, "rate_limit"],
  [504, "timeout"],
]) {
  test("do not repeat a model call after HTTP " + status, async (t) => {
    const mock = t.mock.method(globalThis, "fetch", async () => outage(status));
    const r = await (await api(failover)).json();
    assert.equal(r.status, "failed_provider_" + kind);
    assert.equal(mock.mock.callCount(), 1);
  });
}
test("honor Retry-After on model overload", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () =>
    outage(503, { "Retry-After": "45" }),
  );
  const r = await (await api(failover)).json();
  assert.equal(mock.mock.callCount(), 1);
  assert.equal(r.attempts[0].provider.retryAfterSeconds, 45);
  assert.match(r.attempts[0].error, /45 seconds/);
});
test("do not replay completed tool steps on a failed planner turn", async (t) => {
  let calls = 0;
  t.mock.method(globalThis, "fetch", async () =>
    ++calls === 1
      ? answer([{ functionCall: { name: "compute", args: { task: "1+2" } } }])
      : outage(),
  );
  const r = await (await api(failover)).json();
  assert.equal(calls, 2);
  assert.equal(r.status, "failed_provider_unavailable");
  assert.equal(r.steps.length, 1);
  assert.equal(r.steps[0].answer, "3");
});
test("avoid automatic retry for timeout, network and malformed responses", async (t) => {
  const errors = ["timeout", "network", "response"];
  let n = 0;
  t.mock.method(globalThis, "fetch", async () => {
    n++;
    if (n === 1) throw new DOMException("test", "TimeoutError");
    if (n === 2) throw new Error(chat.key);
    return new Response("<html>");
  });
  for (const kind of errors) {
    const r = await (await api(failover)).json();
    assert.equal(r.status, "failed_provider_" + kind);
    assert.equal(r.attempts.length, 1);
    assert(!JSON.stringify(r).includes(chat.key));
  }
  assert.equal(n, 3);
});
test("prefer a stable versioned Flash model from account discovery", async (t) => {
  t.mock.method(globalThis, "fetch", async () =>
    Response.json({
      models: [
        "gemini-flash-latest",
        "gemini-3-flash-preview",
        "gemini-2.5-flash",
        "gemini-2.5-flash",
      ].map((id) => ({
        name: "models/" + id,
        supportedGenerationMethods: ["generateContent"],
      })),
    }),
  );
  const ids = await models(chat.key);
  assert.equal(ids[0], "gemini-2.5-flash");
  assert.equal(ids.length, 3);
});
test("client abort on a server error prevents a new chargeable attempt", async (t) => {
  const controller = new AbortController();
  const mock = t.mock.method(globalThis, "fetch", async () => {
    controller.abort();
    return outage();
  });
  const response = await POST(
    new Request("http://localhost/api/run", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(failover),
      signal: controller.signal,
    }),
  );
  const result = await response.json();
  assert.equal(mock.mock.callCount(), 1);
  assert.equal(result.status, "failed_provider_cancelled");
  assert.equal(result.attempts.length, 1);
});
test("an already cancelled planner never contacts the provider", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => outage());
  const result = await execute(
    gemini("hello", "", chat.key, chat.model, [], false, AbortSignal.abort()),
  );
  assert.equal(result.status, "failed_provider_cancelled");
  assert.equal(mock.mock.callCount(), 0);
});
test("outage lab exercises all three policies offline with no credential access", async (t) => {
  const mock = t.mock.method(globalThis, "fetch", async () => outage());
  const rows = await (
    await api({ action: "compare", id: labCases.length })
  ).json();
  assert.equal(mock.mock.callCount(), 0);
  assert.deepEqual(
    rows.map((r) => [r.policy, r.status, r.attempts.length]),
    [
      ["No backup", "failed_provider_unavailable", 1],
      ["Backup available", "recovered_via_fallback", 2],
      ["Both unavailable", "failed_provider_unavailable", 2],
    ],
  );
  assert(
    rows.every(
      (r) =>
        r.demo &&
        r.name === "Gemini outage" &&
        r.attempts[0].provider.httpStatus === 503,
    ),
  );
  assert.equal(rows[1].verdict, "unverified");
  assert.equal(rows[1].answeredBy, "Backup");
  assert.equal(rows[2].answer, "");
  assert.equal(new Set(rows.map((r) => r.id)).size, 3);
});
