// Render the actual components in Node. Only transform our local TSX files.
import { test } from "node:test";
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { readFileSync } from "node:fs";
import ts from "typescript";
import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
const hooks = registerHooks({
  resolve(specifier, context, next) {
    if (
      specifier === "./orb" &&
      context.parentURL.endsWith("/app/model-progress.tsx")
    )
      return next("./orb.tsx", context);
    return next(specifier, context);
  },
  load(url, context, next) {
    if (
      !url.startsWith(new URL("../app/", import.meta.url).href) ||
      !url.endsWith(".tsx")
    )
      return next(url, context);
    const { outputText } = ts.transpileModule(
      readFileSync(new URL(url), "utf8"),
      {
        compilerOptions: {
          target: ts.ScriptTarget.ES2022,
          module: ts.ModuleKind.ESNext,
          jsx: ts.JsxEmit.ReactJSX,
        },
      },
    );
    return { format: "module", shortCircuit: true, source: outputText };
  },
});
const { ModelReview, RetryButton } = await import("../app/model-review.tsx");
const { Result, restoreRun } = await import("../app/results.tsx");
const { default: ModelProgress } = await import("../app/model-progress.tsx");
const { default: ReplyCheck } = await import("../app/reply-check.tsx");
hooks.deregister();
const render = (component, props) =>
  renderToStaticMarkup(createElement(component, props));
const old = {
  id: "example",
  name: "gemini-flash-latest",
  task: "Hello",
  time: "2026-01-01T00:00:00Z",
  mode: "auto",
  reason: "A second execution could duplicate the action or its cost.",
  verdict: "failed",
  status: "failed_non_idempotent",
  answer: "",
  elapsed: 29762,
  attempts: [
    {
      name: "gemini-flash-latest",
      error: "Gemini is temporarily unavailable.",
      action: "Stop",
      reason: "",
      cause: "transient",
      ms: 29762,
      wait: 0,
    },
  ],
};
test("old provider traces show an actionable status without guessing a code", () => {
  const r = restoreRun(old);
  assert.equal(r.originalStatus, old.status);
  for (const providerControls of ["Try again", "Reconnect Gemini"]) {
    const html = render(Result, { r, providerControls });
    assert(html.includes(providerControls));
    assert.match(html, /Gemini unavailable/);
    assert.match(html, /29.8 s/);
    assert.doesNotMatch(html, /HTTP |Blocked duplicate|No output to verify/);
  }
  assert.equal(restoreRun({ ...old, name: "Dispatch" }).status, old.status);
  assert.equal(
    restoreRun({ ...old, status: "failed_timeout_unsafe" }).status,
    "failed_provider_timeout",
  );
});
test("review includes actual data scope, billing, model and escaped prompt", () => {
  const props = {
    model: "gemini-primary",
    prompt: "<b>test</b>",
    auto: true,
    backup: "gemini-secondary",
    retry: true,
    filename: "file.csv",
  };
  const html = render(ModelReview, props);
  for (const text of [
    "gemini-primary",
    "gemini-secondary",
    "file.csv",
    "without tools",
    "charges",
    "three requests",
    "new run",
    "Cancel",
    "Send to Gemini",
    "&lt;b&gt;",
  ])
    assert(html.includes(text), text);
  assert.doesNotMatch(
    render(ModelReview, {
      ...props,
      backup: "",
      retry: false,
      filename: undefined,
      auto: false,
    }),
    /attachment|new run|three requests|503/,
  );
});
test("retry delay applies to the indicated model and expires", () => {
  const model = old.name;
  const run = {
    time: new Date().toISOString(),
    attempts: [{ name: model, provider: { retryAfterSeconds: 30 } }],
  };
  assert.match(render(RetryButton, { run, model }), /disabled/);
  assert.doesNotMatch(render(RetryButton, { run, model: "other" }), /disabled/);
  assert.doesNotMatch(
    render(RetryButton, { run: { ...run, time: old.time }, model }),
    /disabled/,
  );
});
test("a simulated outage cannot trigger a paid retry", () => {
  const html = render(Result, {
    r: { ...restoreRun(old), demo: true },
    providerControls: "Try again",
  });
  assert.doesNotMatch(html, /Try again/);
  assert.match(html, /Demo/);
});
test("24 seconds elapsed shows the current request limit and safe stop action", (t) => {
  const fixed = 1_800_000_000_000;
  t.mock.method(Date, "now", () => fixed);
  const primary = "gemini-4-helium";
  const live = {
    model: primary,
    started: fixed - 24000,
    limit: 45000,
    turn: 1,
    draft: "",
  };
  const html = render(ModelProgress, {
    live,
    primary,
    backup: "",
    simulation: false,
  });
  for (const text of [
    "24 s elapsed",
    "45 s limit per model request",
    primary,
    "Stop waiting",
    "keep your prompt",
  ])
    assert(html.includes(text), text);
  assert.doesNotMatch(html, /approved backup|completed|Receiving answer/);
});
test("live previews label incomplete data and escape model text", () => {
  const live = {
    model: "gemini-backup",
    started: Date.now(),
    limit: 45000,
    turn: 1,
    draft: "<script>fake()</script>",
  };
  const html = render(ModelProgress, {
    live,
    primary: "gemini-primary",
    backup: live.model,
    simulation: false,
  });
  assert.match(html, /Incomplete text/);
  assert.match(html, /approved backup/);
  assert.match(html, /&lt;script&gt;/);
  assert.doesNotMatch(html, /<script>/);
});
test("stop control is before every part of the layout that changes during streaming", () => {
  const primary = "gemini-4-helium";
  for (const draft of ["", "test", "extended preview ".repeat(100)]) {
    const html = render(ModelProgress, {
      live: {
        model: primary,
        started: Date.now(),
        turn: 1,
        limit: 45000,
        draft,
      },
      primary,
      backup: "",
      simulation: false,
    });
    const stop = html.indexOf("Stop waiting");
    assert(stop > 0);
    assert(stop < html.indexOf('role="status"'));
    assert(stop < html.indexOf(draft ? "<pre" : "<canvas"));
  }
});
test("model discovery, pending check, cooldown and generation are distinct", () => {
  const initial = render(ReplyCheck, { started: 0 });
  assert.match(initial, /Reply untested/);
  assert.match(initial, /one request/);
  assert.match(initial, /may incur a charge/);
  assert.doesNotMatch(initial, /Reply received/);
  assert.match(render(ReplyCheck, { started: Date.now() }), /Stop waiting/);
  const cooled = render(ReplyCheck, {
    started: 0,
    status: {
      received: false,
      message: "Access denied",
      time: Date.now(),
      waitUntil: Date.now() + 60_000,
    },
  });
  assert.match(cooled, /disabled/);
  assert.match(cooled, /Access denied/);
  assert.match(
    render(ReplyCheck, {
      started: 0,
      status: { received: true, message: "Complete", time: Date.now() },
    }),
    /Reply received/,
  );
});
test("concise greeting is one request by default with a review", () => {
  const html = render(ModelReview, {
    model: "gemini-test",
    auto: true,
    prompt: "yoooooo",
    concise: true,
  });
  assert.match(html, /checked/);
  assert.match(html, /one request without tools/);
  assert.match(html, /Send to Gemini/);
});
