"use client";
import { useState, useRef, useEffect, type ReactNode } from "react";
import {
  Plus,
  PanelsTopLeft,
  Activity,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  GitCompare,
  Menu,
  History,
  Blocks,
  FlaskConical,
  ChartNoAxesColumn,
  Settings2,
  CircleHelp,
  Paperclip,
  Play,
  ChevronDown,
  ChevronRight,
  X,
  Check,
  SlidersHorizontal,
  Workflow,
  BookOpen,
  LoaderCircle,
  FileText,
  Search,
  AlertTriangle,
  KeyRound,
  Cpu,
  Cable,
  Sparkles,
} from "lucide-react";
import {
  RunList,
  Archive,
  Comparison,
  Workflow as FlowBuilder,
} from "./collections";
import { localTool, isGreeting, runLocal } from "../lib/shar/local";
import {
  recordReply,
  interrupted,
  statusKey,
  testPayload,
  type StatusMap,
} from "../lib/shar/connection";
import ReplyCheck from "./reply-check";
import { historyKey, isSavedRun, storeRuns } from "../lib/shar/history";
import { presets, type Flow } from "../lib/shar/workflows";
import Wave from "./wave";
import { ModelReview, RetryButton } from "./model-review";
import Orb from "./orb";
import ModelProgress from "./model-progress";
import {
  readRun,
  advance,
  STREAM_TYPE,
  TURN_MS,
  type Progress,
  type LiveState,
} from "../lib/shar/live";
import { examples } from "./catalog";
import { Result, Bench, restoreRun, type Run } from "./results";
import {
  labOptions as scenarios,
  streamIndex,
  outageIndex,
  type Report,
} from "../lib/shar/scenarios";

const pages = [
  "Workspace",
  "Run history",
  "Tool library",
  "Recovery lab",
  "Benchmarks",
  "Workflows",
];
const icons = [
  PanelsTopLeft,
  History,
  Blocks,
  FlaskConical,
  ChartNoAxesColumn,
  Workflow,
];
const modes = { auto: "Auto", tools: "Built-in tools", gemini: "Gemini" };
type Mode = keyof typeof modes;
type Draft = {
  prompt: string;
  mode: Mode;
  file?: { name: string; text: string };
  expected: string;
  inject: boolean;
  guard: boolean;
};
type Dialog =
  | "Review task"
  | "Settings"
  | "Help"
  | "Controls"
  | "Mode"
  | "Clear history"
  | "";
const prompts = [
  "Calculate 18% of 12500",
  "Summarize the attached text",
  "Convert 12 km to miles",
];
function Toggle({
  on,
  change,
  children,
  disabled = false,
}: {
  disabled?: boolean;
  on: boolean;
  change: (n: boolean) => void;
  children: ReactNode;
}) {
  return (
    <button
      disabled={disabled}
      className="switch"
      role="switch"
      aria-checked={on}
      onClick={() => change(!on)}
    >
      {children}
      <i />
    </button>
  );
}
function Modal({
  title,
  close,
  children,
}: {
  title: string;
  close: () => void;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const d = ref.current!;
    d.showModal();
    return () => d.close();
  }, []);
  return (
    <dialog
      ref={ref}
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      aria-label={title}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <section className="stack">
        <div className="line">
          <h2>{title}</h2>
          <button aria-label="Close" className="icon" onClick={close}>
            <X />
          </button>
        </div>
        {children}
      </section>
    </dialog>
  );
}
async function post<T>(
  data: object,
  signal?: AbortSignal,
  emit?: Progress,
): Promise<T> {
  const res = await fetch("/api/run", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(emit ? { Accept: STREAM_TYPE } : {}),
    },
    body: JSON.stringify(data),
    signal: signal ?? AbortSignal.timeout(15000),
  });
  if (
    res.ok &&
    emit &&
    res.headers.get("content-type")?.startsWith(STREAM_TYPE)
  )
    return (await readRun(res, emit)) as T;
  if (!res.ok && !res.headers.get("content-type")?.includes("application/json"))
    throw new Error(
      "SHAR returned HTTP " +
        res.status +
        ". Check the connection before trying again.",
    );
  const body = (await res.json()) as T & { error?: string };
  if (!res.ok)
    throw new Error(body.error || "The request failed. Please try again.");
  return body;
}
export default function Home() {
  const [flow, setFlow] = useState<Flow>(presets[0].flow);
  const [compare, compared] = useState<Run[]>([]);
  const [samples, sampled] = useState<Run[]>([]);
  const [from, back] = useState(0);
  const [storageError, storage] = useState(false);
  const [reading, setReading] = useState(false);
  const readVersion = useRef(0);
  const [page, change] = useState(0),
    [side, setSide] = useState(false),
    [collapsed, collapse] = useState(false);
  const [prompt, write] = useState(""),
    [file, attach] = useState<{ name: string; text: string }>();
  const [expected, expectOutput] = useState("");
  const [mode, choose] = useState<Mode>("auto"),
    [guard, protect] = useState(false),
    [inject, simulate] = useState(false);
  const [runs, save] = useState<Run[]>([]),
    [current, show] = useState<Run>(),
    [report, setReport] = useState<Report>();
  const [busy, wait] = useState(false),
    [online, ready] = useState<boolean>(),
    [error, fail] = useState(""),
    [query, search] = useState("");
  const [review, setReview] = useState<{ draft: Draft; retry?: Run }>();
  const [live, setLive] = useState<LiveState>();
  const [streaming, setStreaming] = useState(true);
  const [backup, selectBackup] = useState("");
  function selectPrimary(value: string) {
    pick(value);
    if (value === backup) selectBackup("");
  }
  const [modal, open] = useState<Dialog>(""),
    [model, pick] = useState(""),
    [available, options] = useState<string[]>([]);
  const [note, info] = useState(""),
    [checking, check] = useState(false),
    [selected, select] = useState(1);
  const input = useRef<HTMLTextAreaElement>(null),
    upload = useRef<HTMLInputElement>(null),
    credential = useRef(""),
    keyInput = useRef<HTMLInputElement>(null),
    controller = useRef<AbortController | null>(null);
  const connected = !!model;
  const probe = useRef<AbortController | null>(null);
  const [tested, updateTested] = useState<StatusMap>({});
  const [started, startCheck] = useState(0);
  const status = tested[statusKey(model, streaming)];
  const detected =
    prompt.trim() && mode !== "gemini"
      ? localTool(prompt, file?.text, file?.name, connected && mode !== "tools")
      : null;
  const localOnly = mode === "tools" || !!expected.trim() || inject;
  const route = reading
    ? "Reading file…"
    : detected
      ? detected.name + " · On device"
      : !prompt.trim()
        ? mode === "gemini"
          ? "Direct reply"
          : "Built-in tools ready"
        : localOnly
          ? "Choose a built-in command"
          : connected
            ? "Gemini · " + model
            : "Gemini required";
  async function testReply() {
    if (!model || !credential.current || probe.current || checking || busy)
      return;
    const ac = new AbortController();
    probe.current = ac;
    const timeout = window.setTimeout(
      () => ac.abort("timeout"),
      TURN_MS + 5000,
    );
    startCheck(Date.now());
    try {
      const trace = await post<Run>(
        testPayload(model, credential.current),
        ac.signal,
        streaming ? () => {} : undefined,
      );
      ac.signal.throwIfAborted();
      if (!trace.attempts?.length || trace.name !== model)
        throw new SyntaxError();
      updateTested((prev) => recordReply(prev, trace, streaming));
      pingVersion.current++;
      ready(true);
    } catch {
      const reason = ac.signal.aborted
        ? ac.signal.reason === "timeout"
          ? "The reply check timed out."
          : "Stopped waiting."
        : "Could not confirm a reply through SHAR.";
      updateTested((prev) =>
        interrupted(
          prev,
          model,
          streaming,
          reason + " The original request may still finish.",
        ),
      );
      if (!ac.signal.aborted) void health();
    } finally {
      window.clearTimeout(timeout);
      probe.current = null;
      startCheck(0);
    }
  }
  async function loadSamples() {
    try {
      const list = (await runLocal(
        { action: "samples" },
        new AbortController().signal,
      )) as Run[];
      sampled(list.map((r, i) => ({ ...r, task: scenarios[[1, 9, 4][i]][1] })));
    } catch {
      sampled([]);
    }
  }
  const pingVersion = useRef(0);
  async function health() {
    const version = ++pingVersion.current;
    ready(undefined);
    try {
      const res = await fetch("/api/run", {
        cache: "no-store",
        signal: AbortSignal.timeout(10000),
      });
      const ok =
        res.ok && ((await res.json()) as { ready: boolean }).ready === true;
      if (version === pingVersion.current) ready(ok);
    } catch {
      if (version === pingVersion.current) ready(false);
    }
  }
  useEffect(() => {
    void health();
    void loadSamples();
    try {
      const data = JSON.parse(sessionStorage.getItem(historyKey) || "[]");
      if (Array.isArray(data))
        save(data.filter(isSavedRun).slice(0, 20).map(restoreRun));
    } catch {}
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") {
        if (!document.querySelector("dialog[open],.mobile-open"))
          controller.current?.abort();
        setSide(false);
      }
      if (
        (e.ctrlKey || e.metaKey) &&
        e.key === "k" &&
        !document.querySelector("dialog[open]")
      ) {
        e.preventDefault();
        if (!controller.current) newTask();
      }
    }
    function resize() {
      if (window.innerWidth > 900) setSide(false);
    }
    function offline() {
      pingVersion.current++;
      ready(false);
    }
    window.addEventListener("offline", offline);
    window.addEventListener("online", health);
    window.addEventListener("resize", resize);
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("offline", offline);
      window.removeEventListener("online", health);
      window.removeEventListener("resize", resize);
      probe.current?.abort();
      controller.current?.abort();
      window.removeEventListener("keydown", key);
    };
  }, []);
  function persist(next: Run[]) {
    save(next);
    try {
      storage(!storeRuns(sessionStorage, next));
    } catch {
      storage(true);
    }
  }
  function go(n: number, r?: Run) {
    if (controller.current) return;
    change(n);
    compared([]);
    show(r);
    setSide(false);
    fail("");
    search("");
    open("");
    window.scrollTo(0, 0);
  }
  function newTask(text = "", test = false) {
    if (controller.current) return;
    go(0);
    back(0);
    readVersion.current++;
    setReading(false);
    write(text);
    attach(undefined);
    simulate(test);
    expectOutput("");
    if (text) choose("auto");
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(text.length, text.length);
    });
  }
  function inspect(r: Run) {
    back(page);
    go(0, r);
  }
  function remember(r: Run) {
    show(r);
    persist([r, ...runs].slice(0, 20));
    window.scrollTo(0, 0);
  }
  function settings() {
    info("");
    setSide(false);
    open("Settings");
  }
  async function connect() {
    if (checking || probe.current) return;
    const key = keyInput.current?.value.trim();
    if (!key) return info("Enter a Gemini key to load your models.");
    check(true);
    info("");
    try {
      const data = await post<{ models: string[] }>({ action: "models", key });
      if (!Array.isArray(data.models) || !data.models.length)
        throw new Error("No text models were found for this key.");
      credential.current = key;
      updateTested({});
      pingVersion.current++;
      ready(true);
      fail("");
      options(data.models);
      selectBackup("");
      pick(data.models[0]);
      choose("auto");
      info("");
    } catch (e) {
      info(
        e instanceof Error && e.name === "Error"
          ? e.message
          : "Could not load Gemini models. Check your connection and try again.",
      );
    } finally {
      check(false);
    }
  }
  async function execute(
    action: "task" | "demo" | "benchmark" | "compare" | "workflow",
    retry?: Run,
  ) {
    if (retry?.filename) return;
    return submit(action, retry, {
      prompt: retry ? retry.task : prompt,
      mode: retry ? (retry.mode === "auto" ? "auto" : "gemini") : mode,
      file: retry ? undefined : file,
      expected: retry ? "" : expected,
      inject: retry ? false : inject,
      guard: retry ? retry.guard : guard,
    });
  }
  async function submit(
    action: "task" | "demo" | "benchmark" | "compare" | "workflow",
    retry: Run | undefined,
    draft: Draft,
    approved = false,
    quick = false,
  ) {
    const { prompt, mode, file, expected, inject, guard } = draft;
    if (busy || controller.current || (action === "task" && reading)) return;
    if (
      action === "workflow" &&
      credential.current &&
      flow.input.includes(credential.current)
    ) {
      fail("Remove your key from the workflow input.");
      return;
    }
    if (action === "task" && prompt.length > 12000) {
      fail("Use at most 12,000 characters for a task.");
      return;
    }
    if (action === "task" && !prompt.trim()) {
      fail("Enter a task or select a quick start below.");
      input.current?.focus();
      return;
    }
    if (
      action === "task" &&
      credential.current &&
      (prompt.includes(credential.current) ||
        expected.includes(credential.current) ||
        file?.text.includes(credential.current) ||
        file?.name.includes(credential.current))
    ) {
      fail("Remove your key from the task or attachment before continuing.");
      return;
    }
    if (action === "task" && (file?.name.length ?? 0) > 300) {
      fail("Use a filename of 300 characters or fewer.");
      return;
    }
    const tool =
      action === "task" && mode !== "gemini"
        ? localTool(
            prompt,
            file?.text,
            file?.name,
            connected && mode !== "tools",
          )
        : null;
    const useModel = action === "task" && !tool;
    if (useModel) {
      if (inject || expected.trim()) {
        fail(
          "Failure injection and expected output require a built-in tool. Clear them in Recovery to use Gemini.",
        );
        return;
      }
      if (mode === "tools") {
        fail(
          "This command is outside the built-in tools. Choose an example from the tool library or switch to Auto.",
        );
        return;
      }
      if (!connected || !credential.current) {
        settings();
        info("This task needs Gemini. Your draft is waiting in the workspace.");
        return;
      }
    }
    if (useModel && !approved) {
      setReview({ draft, retry });
      open("Review task");
      return;
    }
    const ac = new AbortController();
    const timeout = window.setTimeout(
      () => ac.abort("timeout"),
      useModel ? 150000 : 20000,
    );
    controller.current = ac;
    const simulation = action === "demo" && selected === streamIndex;
    const showProgress = useModel || simulation;
    const liveEnabled = (useModel && streaming) || simulation;
    setLive(
      showProgress
        ? {
            model: simulation ? "Simulated model" : model,
            started: Date.now(),
            turn: liveEnabled ? 0 : -1,
            limit: TURN_MS,
            draft: "",
          }
        : undefined,
    );
    const update: Progress = (event) => {
      const time = Date.now();
      if (!ac.signal.aborted && controller.current === ac)
        setLive((prev) => (prev ? advance(prev, event, time) : prev));
    };
    wait(true);
    compared([]);
    back(0);
    fail("");
    show(undefined);
    open("");
    if (action === "benchmark") setReport(undefined);
    try {
      const data = useModel
        ? await post<Run>(
            {
              action: "task",
              prompt,
              mode,
              file: file?.text,
              filename: file?.name,
              guard,
              model,
              backup,
              allowBackup: !!backup,
              quick,
              key: credential.current,
            },
            ac.signal,
            liveEnabled ? update : undefined,
          )
        : ((await runLocal(
            action === "task"
              ? { action, tool: tool!, expected, inject, guard }
              : action === "workflow"
                ? { action, flow, guard }
                : { action, id: selected, guard },
            ac.signal,
            simulation ? update : undefined,
          )) as Run | Report | Run[]);
      ac.signal.throwIfAborted();
      if (useModel && !Array.isArray(data)) {
        pingVersion.current++;
        ready(true);
        updateTested((prev) => recordReply(prev, data, streaming));
      }
      if (action === "compare" && Array.isArray(data)) {
        const list = (data as Run[]).map((r) => ({
          ...r,
          localDemo: true,
          task: scenarios[selected][1],
        }));
        compared(list);
        show(list[selected !== outageIndex && guard ? 2 : 1]);
        persist([...list, ...runs].slice(0, 20));
      } else if (Array.isArray(data)) setReport(data as Report);
      else {
        remember({
          ...data,
          localDemo: !useModel && data.demo,
          onDevice: !useModel,
          task:
            action === "demo"
              ? scenarios[selected][1]
              : action === "workflow"
                ? flow.commands.join(" → ")
                : prompt,
          mode: action === "task" ? mode : undefined,
          filename: action === "task" ? file?.name : undefined,
        });
        if (action === "task" && !retry) {
          write("");
          attach(undefined);
          simulate(false);
          expectOutput("");
        }
      }
    } catch (e) {
      if (useModel)
        updateTested((prev) =>
          interrupted(
            prev,
            model,
            streaming,
            ac.signal.aborted
              ? "No reply confirmed. The wait ended."
              : "SHAR could not confirm a complete reply.",
          ),
        );
      if (retry) show(retry);
      if (ac.signal.aborted)
        fail(
          ac.signal.reason === "timeout"
            ? "The request timed out. Check the connection before trying again."
            : useModel
              ? "Stopped waiting. A request that already reached Gemini may still finish."
              : "Stopped waiting. No result was saved.",
        );
      else if (e instanceof TypeError || e instanceof SyntaxError) {
        fail(
          useModel
            ? "The reply was interrupted. No partial answer was saved. The original request may still finish."
            : "The local task could not finish. Check the input and try again.",
        );
        if (useModel) void health();
      } else fail(e instanceof Error ? e.message : "Could not run this task.");
    } finally {
      window.clearTimeout(timeout);
      setLive(undefined);
      wait(false);
      controller.current = null;
    }
  }
  async function read(f?: File) {
    if (!f || controller.current) return;
    const version = ++readVersion.current;
    setReading(false);
    fail("");
    attach(undefined);
    if (!/\.(txt|md|csv|tsv|json|log)$/i.test(f.name) || f.size > 180000) {
      fail("Attach a small TXT, Markdown, CSV, TSV, LOG or JSON file.");
      return;
    }
    try {
      setReading(true);
      const text = await f.text();
      if (version !== readVersion.current) return;
      setReading(false);
      if (!text.trim() || text.length > 60000 || text.includes("\0")) {
        fail("Choose a nonempty text file under 60,000 characters.");
        return;
      }
      attach({ name: f.name, text });
      write((previous) =>
        previous.trim()
          ? previous
          : /\.json$/i.test(f.name)
            ? "Format JSON"
            : /\.(csv|tsv)$/i.test(f.name)
              ? "Analyze CSV"
              : /\.log$/i.test(f.name)
                ? "Analyze logs"
                : "Summarize",
      );
      input.current?.focus();
    } catch {
      if (version !== readVersion.current) return;
      setReading(false);
      fail("Could not read this file.");
    }
  }
  const problem = error && (
    <div role="alert" className="problem">
      <AlertTriangle />
      <span>{error}</span>
      {error.includes("language model") && (
        <button className="quiet" onClick={settings}>
          Settings
        </button>
      )}
      <button className="icon" aria-label="Dismiss" onClick={() => fail("")}>
        <X />
      </button>
    </div>
  );
  const working =
    busy &&
    (live ? (
      <ModelProgress
        live={live}
        primary={model}
        backup={backup}
        simulation={page === 3}
        cancel={() => controller.current?.abort()}
      />
    ) : (
      <section className="working" role="status">
        <Orb active />
        <h2>
          {page === 4
            ? "Comparing recovery policies…"
            : page === 3
              ? "Running scenario…"
              : "Running task…"}
        </h2>
        <button
          onClick={() => controller.current?.abort()}
          className="secondary"
        >
          Cancel
        </button>
      </section>
    ));
  const result = current && (
    <Result
      key={current.id}
      r={current}
      providerControls={
        connected ? (
          <div className="line wrap provider-actions">
            <label className="select grow">
              <select
                aria-label="Model for next request"
                value={model}
                onChange={(e) => selectPrimary(e.target.value)}
              >
                {available.map((id) => (
                  <option key={id}>{id}</option>
                ))}
              </select>
              <ChevronDown />
            </label>
            {!current.filename && (
              <RetryButton
                key={model}
                run={current}
                model={model}
                start={() => execute("task", current)}
              />
            )}
            <button className="quiet" onClick={settings}>
              <Settings2 />
              Settings
            </button>
            {current.filename && (
              <small>
                Choose Edit task and reattach your file before sending it again.
              </small>
            )}
          </div>
        ) : (
          <button className="primary provider-actions" onClick={settings}>
            <Cable />
            Reconnect Gemini
          </button>
        )
      }
      reuse={
        !current.demo || !scenarios.some(([name]) => name === current.name)
          ? () => {
              if (current.flow) {
                setFlow(current.flow);
                protect(current.guard);
                go(5);
                return;
              }
              newTask(current.task, current.demo);
              expectOutput(current.expected ?? "");
              protect(current.guard);
              choose(current.mode ?? "auto");
              if (current.filename)
                fail(
                  "Reattach " +
                    current.filename +
                    " before running again. The original attachment is not saved.",
                );
            }
          : undefined
      }
    />
  );
  return (
    <div
      className={
        "shell " + (collapsed ? "collapsed " : "") + (side ? "mobile-open" : "")
      }
    >
      {side && (
        <button
          aria-label="Close menu"
          className="scrim"
          onClick={() => setSide(false)}
        />
      )}
      <aside>
        <div className="brand">
          <svg viewBox="0 0 38 36" aria-hidden>
            <path d="M13 3h23l-5 8H8z" fill="#d6c7ff" />
            <path d="M8 14h23l-5 8H3z" fill="#ab90ff" />
            <path d="M8 25h23l-5 8H3z" fill="#8867ec" />
          </svg>
          <strong>SHAR</strong>
          <button
            className="icon desktop"
            aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            onClick={() => collapse(!collapsed)}
          >
            {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
          </button>
          <button
            className="icon mobile"
            aria-label="Close sidebar"
            onClick={() => setSide(false)}
          >
            <X />
          </button>
        </div>
        <nav aria-label="Main">
          {[0, 1, 2, 5, 3, 4].map((i) => {
            const Icon = icons[i];
            return (
              <button
                key={i}
                aria-label={pages[i]}
                title={pages[i]}
                aria-current={page === i ? "page" : undefined}
                disabled={busy}
                onClick={() => {
                  back(0);
                  go(i);
                }}
              >
                <Icon />
                <span>{pages[i]}</span>
                {i === 1 && runs.length > 0 && <small>{runs.length}</small>}
              </button>
            );
          })}
        </nav>
        <div className="spacer" />
        <div className="side-bottom">
          <button
            aria-label="Settings"
            title="Settings"
            onClick={settings}
            disabled={busy}
          >
            <Settings2 />
            <span>Settings</span>
          </button>
          <button
            aria-label="Help and shortcuts"
            title="Help and shortcuts"
            onClick={() => {
              setSide(false);
              open("Help");
            }}
          >
            <CircleHelp />
            <span>Help & shortcuts</span>
          </button>
          <div className="connection">
            <button
              title="Check the SHAR server. Gemini is tested separately in Settings."
              aria-label="Check runtime connection"
              onClick={() => {
                void health();
                void loadSamples();
              }}
            >
              <i
                className={
                  "light " + (online ? "up" : online === false ? "down" : "")
                }
              />
              <span>
                {online
                  ? "SHAR online"
                  : online === false
                    ? "Check server"
                    : "Connecting"}
              </span>
              <RefreshCw className={online === undefined ? "spin" : ""} />
            </button>
          </div>
        </div>
      </aside>
      <main inert={side || undefined}>
        <header className="mobile">
          <button
            className="icon"
            aria-label="Open menu"
            onClick={() => setSide(true)}
          >
            <Menu />
          </button>
          <strong>SHAR</strong>
          <div className="spacer" />
          <button className="quiet" onClick={health}>
            <i
              className={
                "light " + (online ? "up" : online === false ? "down" : "")
              }
            />
            {online
              ? "SHAR online"
              : online === false
                ? "Check server"
                : "Connecting"}
          </button>
        </header>
        {storageError && (
          <p role="status" className="notice">
            Some history may only be in memory. Export your runs before
            refreshing.
          </p>
        )}
        {page === 0 && !current && !busy ? (
          <div className="home">
            <div className="hero">
              <Wave />
              <div className="eyebrow">
                <Activity />
                Self-Healing Agent Runtime
              </div>
              <h1>Workspace</h1>
              <p>Run a task and inspect every recovery decision.</p>
            </div>
            <div className="center">
              <div
                className="composer"
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  void read(e.dataTransfer.files[0]);
                }}
              >
                {file && (
                  <div className="file">
                    <FileText />
                    <span>{file.name}</span>
                    <button
                      aria-label="Remove file"
                      onClick={() => attach(undefined)}
                    >
                      <X />
                    </button>
                  </div>
                )}
                <textarea
                  aria-label="Task"
                  ref={input}
                  rows={3}
                  maxLength={12000}
                  placeholder="Describe a task, paste data, or drop a file here…"
                  value={prompt}
                  onChange={(e) => {
                    write(e.target.value);
                    fail("");
                  }}
                  onKeyDown={(e) => {
                    if (
                      e.key === "Enter" &&
                      !e.shiftKey &&
                      !e.nativeEvent.isComposing
                    ) {
                      e.preventDefault();
                      void execute("task");
                    }
                  }}
                />
                <div className="line toolbar">
                  <input
                    hidden
                    ref={upload}
                    type="file"
                    accept=".txt,.csv,.tsv,.md,.json,.log"
                    onChange={(e) => {
                      void read(e.target.files?.[0]);
                      e.target.value = "";
                    }}
                  />
                  <button
                    className="icon"
                    aria-label="Attach file"
                    title="Attach text, CSV or JSON"
                    onClick={() => upload.current?.click()}
                  >
                    <Paperclip />
                  </button>
                  <span className="divider" />
                  <button
                    aria-label={"Mode · " + modes[mode]}
                    className="quiet mode"
                    onClick={() => open("Mode")}
                  >
                    <Workflow />
                    {modes[mode]}
                    <ChevronDown />
                  </button>
                  <button
                    className={
                      "quiet recover " +
                      (inject || guard || expected.trim() ? "selected" : "")
                    }
                    aria-label="Recovery controls"
                    title="Recovery controls"
                    onClick={() => open("Controls")}
                  >
                    <SlidersHorizontal />
                    <span>Recovery</span>
                  </button>
                  <div className="spacer" />
                  <button
                    className="primary"
                    disabled={reading}
                    title="Run task (Enter)"
                    onClick={() => execute("task")}
                  >
                    <Play fill="currentColor" />
                    {reading ? "Reading…" : "Run task"}
                  </button>
                </div>
              </div>
              <div className="connection-strip">
                <span title={route}>
                  {detected || (!prompt.trim() && mode !== "gemini") ? (
                    <Cpu />
                  ) : (
                    <Sparkles />
                  )}
                  {route}
                </span>
                <button className="quiet" onClick={settings}>
                  {connected ? (
                    <i
                      className={
                        "light " +
                        (!status ? "" : status.received ? "up" : "down")
                      }
                    />
                  ) : (
                    <Cable />
                  )}
                  {!connected
                    ? "Connect Gemini"
                    : !status
                      ? "Test Gemini"
                      : status.received
                        ? "Reply received"
                        : "Check Gemini"}
                </button>
              </div>
              {(inject || guard || expected.trim() || backup) && (
                <div className="chips flags">
                  {expected.trim() && (
                    <button onClick={() => expectOutput("")}>
                      Expected output <X />
                    </button>
                  )}
                  {inject && (
                    <button onClick={() => simulate(false)}>
                      Inject one failure <X />
                    </button>
                  )}
                  {guard && (
                    <button onClick={() => protect(false)}>
                      Adaptive guard <X />
                    </button>
                  )}
                  {connected && backup && (
                    <button onClick={settings}>
                      {model}
                      {backup ? " · Backup on" : ""}
                    </button>
                  )}
                </div>
              )}
              {online === false && (
                <p className="local-notice" role="status">
                  SHAR could not reach the server. Built-in tools, workflows and
                  the recovery lab still work in this tab.
                </p>
              )}
              {problem}
              <div className="line starters">
                <h2>Quick starts</h2>
                <button className="quiet" onClick={() => go(2)}>
                  View all tools <ChevronRight />
                </button>
              </div>
              <div className="suggestions">
                {examples.slice(0, 4).map((item) => (
                  <button
                    key={item.title}
                    onClick={() => newTask(item.prompt, !!item.inject)}
                  >
                    <span className={"tile " + item.tone}>
                      <item.icon />
                    </span>
                    <b>{item.title}</b>
                    <small>{item.label}</small>
                  </button>
                ))}
              </div>
              <div className="line starters">
                <h2>{runs.length ? "Recent runs" : "Sample runs"}</h2>
                <button
                  className="quiet"
                  onClick={() => go(runs.length ? 1 : 3)}
                >
                  {runs.length ? "View history" : "Open recovery lab"}
                  <ChevronRight />
                </button>
              </div>
              {runs.length || samples.length ? (
                <RunList
                  rows={runs.length ? runs.slice(0, 4) : samples}
                  samples={!runs.length}
                  onView={inspect}
                />
              ) : (
                <button className="secondary" onClick={loadSamples}>
                  Load sample runs
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="content">
            {page === 0 && (
              <div className="line">
                <h1>{busy ? "Task in progress" : "Run details"}</h1>
                {!busy && (
                  <div className="chips">
                    {from !== 0 && (
                      <button className="quiet" onClick={() => go(from)}>
                        {pages[from]}
                      </button>
                    )}
                    <button className="secondary" onClick={() => newTask()}>
                      <Plus />
                      New task
                    </button>
                  </div>
                )}
              </div>
            )}
            {page === 1 && (
              <>
                <Archive
                  rows={runs}
                  onView={inspect}
                  remove={(r) => persist(runs.filter((x) => x.id !== r.id))}
                  clear={() => open("Clear history")}
                />
                {!runs.length && (
                  <button className="secondary" onClick={() => newTask()}>
                    <Plus />
                    New task
                  </button>
                )}
              </>
            )}
            {page === 5 && !busy && !current && (
              <FlowBuilder
                flow={flow}
                set={(f) => {
                  setFlow(f);
                  fail("");
                }}
                run={() => execute("workflow")}
              />
            )}
            {page === 5 && current && (
              <div className="line wrap">
                <h1>Workflow results</h1>
                <button className="secondary" onClick={() => go(5)}>
                  Edit workflow
                </button>
              </div>
            )}
            {page === 2 && (
              <>
                <h1>Tool library</h1>
                <p>
                  Pick an example to customize. Replace the sample data after
                  the colon or attach a text file. For writing and coding,
                  connect Gemini in Settings.
                </p>
                <label className="search">
                  <Search />
                  <input
                    type="search"
                    aria-label="Search tools"
                    value={query}
                    onChange={(e) => search(e.target.value)}
                    placeholder="Search tools and examples"
                  />
                </label>
                {!examples.some((x) =>
                  (x.title + " " + x.prompt)
                    .toLowerCase()
                    .includes(query.toLowerCase()),
                ) && <p>No matching tools.</p>}
                <div className="library">
                  {examples
                    .filter((x) =>
                      (x.title + " " + x.prompt)
                        .toLowerCase()
                        .includes(query.toLowerCase()),
                    )
                    .map((item) => (
                      <button
                        key={item.title}
                        onClick={() => newTask(item.prompt, !!item.inject)}
                      >
                        <span className={"tile " + item.tone}>
                          <item.icon />
                        </span>
                        <div>
                          <b>{item.title}</b>
                          <small>{item.prompt}</small>
                        </div>
                      </button>
                    ))}
                </div>
              </>
            )}
            {page === 3 && (
              <>
                <h1>Recovery lab</h1>
                <p>
                  Run a controlled failure and inspect the decisions SHAR makes.
                  These simulations use no API keys.
                </p>
                <section className="box stack">
                  <label className="select">
                    <select
                      disabled={busy}
                      aria-label="Scenario"
                      value={selected}
                      onChange={(e) => {
                        select(+e.target.value);
                        compared([]);
                        show(undefined);
                        fail("");
                      }}
                    >
                      {[
                        1,
                        outageIndex,
                        streamIndex,
                        4,
                        9,
                        8,
                        3,
                        5,
                        11,
                        2,
                        12,
                        13,
                        14,
                        15,
                        10,
                        16,
                        0,
                        6,
                        7,
                      ].map((i) => (
                        <option value={i} key={i}>
                          {scenarios[i][0]}
                        </option>
                      ))}
                    </select>
                    <ChevronDown />
                  </label>
                  {selected === streamIndex ? (
                    <>
                      <p>
                        Watch a sample answer arrive in pieces. Stop it halfway
                        to test cancellation, or wait for the final trace.
                      </p>
                      {!busy && (
                        <button
                          className="primary outage-run"
                          onClick={() => execute("demo")}
                        >
                          <Play />
                          Start simulation
                        </button>
                      )}
                    </>
                  ) : selected === outageIndex ? (
                    <>
                      <p>
                        Simulate an HTTP 503 from Gemini. Compare what happens
                        with no backup, a working backup and two unavailable
                        models.
                      </p>
                      {!busy && (
                        <button
                          className="primary outage-run"
                          onClick={() => execute("compare")}
                        >
                          <GitCompare /> Simulate outage
                        </button>
                      )}
                    </>
                  ) : (
                    <>
                      <p>{scenarios[selected][1]}</p>
                      {!busy && (
                        <div className="line wrap">
                          <Toggle
                            on={guard}
                            change={(v) => {
                              protect(v);
                              compared([]);
                              show(undefined);
                            }}
                          >
                            Adaptive guard
                          </Toggle>
                          <div className="chips">
                            <button
                              className="secondary"
                              onClick={() => execute("compare")}
                            >
                              <GitCompare />
                              Compare policies
                            </button>
                            <button
                              className="primary"
                              onClick={() => execute("demo")}
                            >
                              <Play />
                              Run scenario
                            </button>
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </section>
              </>
            )}
            {page === 4 && (
              <>
                <div className="line wrap">
                  <h1>Benchmarks</h1>
                  {!busy && (
                    <button
                      className="primary"
                      onClick={() => execute("benchmark")}
                    >
                      <Play />
                      Run benchmark
                    </button>
                  )}
                </div>
                <p>
                  Compare 16 controlled workloads across four configurations
                  with simulated delays. These measurements describe this test
                  suite only.
                </p>
                {!report && !busy && (
                  <section className="box stack">
                    <h2>Configurations</h2>
                    {[
                      "Single attempt without recovery",
                      "Standard bounded recovery",
                      "Standard recovery with observational memory",
                      "Adaptive guard for repeated failures",
                    ].map((s) => (
                      <div key={s} className="chips">
                        <Cpu />
                        {s}
                      </div>
                    ))}
                  </section>
                )}
                {report && <Bench rows={report} />}
              </>
            )}
            {working}
            {problem}
            {!!compare.length && current && (
              <Comparison runs={compare} current={current} view={show} />
            )}
            {page === 0 &&
              current?.demo &&
              scenarios.some((x) => x[0] === current.name) && (
                <button
                  className="secondary"
                  onClick={() => {
                    select(scenarios.findIndex((x) => x[0] === current.name));
                    go(3);
                  }}
                >
                  <FlaskConical />
                  Try in recovery lab
                </button>
              )}
            {page === 0 && current?.flow && (
              <button
                className="secondary"
                onClick={() => {
                  setFlow(current.flow!);
                  protect(current.guard);
                  go(5);
                }}
              >
                Edit workflow
              </button>
            )}
            {result}
          </div>
        )}
      </main>
      {modal && (
        <Modal
          title={
            modal === "Mode"
              ? "Execution mode"
              : modal === "Controls"
                ? "Recovery controls"
                : modal
          }
          close={() => {
            if (probe.current) probe.current.abort();
            if (!checking) {
              setReview(undefined);
              open("");
            }
          }}
        >
          {modal === "Review task" && review && (
            <ModelReview
              model={model}
              backup={backup}
              prompt={review.draft.prompt}
              filename={review.draft.file?.name}
              auto={review.draft.mode === "auto"}
              concise={!review.draft.file && isGreeting(review.draft.prompt)}
              retry={!!review.retry}
              cancel={() => {
                setReview(undefined);
                open("");
              }}
              approve={(quick) => {
                setReview(undefined);
                open("");
                void submit("task", review.retry, review.draft, true, quick);
              }}
            />
          )}
          {modal === "Controls" && (
            <>
              <Toggle
                on={inject}
                change={(v) => {
                  simulate(v);
                  if (v && mode === "gemini") choose("tools");
                }}
              >
                Inject one transient failure
              </Toggle>
              <p>
                Fail the next built-in task once, then retry it safely. The
                trace is marked as a demo. Gemini requests are excluded.
              </p>
              <Toggle on={guard} change={protect}>
                Adaptive guard
              </Toggle>
              <p>
                Escalate instead of retrying two matching failures. This can
                stop a run before a service recovers.
              </p>
              <label htmlFor="expected">
                <b>Expected output</b> · Optional
              </label>
              <textarea
                className="flow-data"
                id="expected"
                rows={2}
                placeholder="For example, 2250"
                maxLength={2000}
                value={expected}
                onChange={(e) => {
                  expectOutput(e.target.value);
                  if (mode === "gemini") choose("tools");
                }}
              />
              <p>
                For a built-in task, require the returned text to match this
                value as well as any tool checks. Outer whitespace is ignored.
              </p>
              <button className="primary" onClick={() => open("")}>
                Done
              </button>
            </>
          )}
          {modal === "Mode" &&
            (["auto", "tools", "gemini"] as Mode[]).map((m, i) => (
              <button
                className="choice"
                key={m}
                onClick={() => {
                  if (m === "gemini" && !connected) {
                    settings();
                    return;
                  }
                  choose(m);
                  if (m === "gemini") {
                    simulate(false);
                    expectOutput("");
                  }
                  open("");
                }}
              >
                {i === 0 ? <Workflow /> : i === 1 ? <Blocks /> : <Sparkles />}
                <div>
                  <b>{modes[m]}</b>
                  <p>
                    {
                      [
                        connected
                          ? "Use a built-in tool first. Gemini can plan up to two read-only tool calls for other requests."
                          : "Choose a built-in tool automatically. Connect Gemini for broader requests.",
                        "Use only deterministic tools. No model calls.",
                        connected
                          ? model +
                            " · Direct text response without tool calls."
                          : "Connect a Gemini key for general text tasks.",
                      ][i]
                    }
                  </p>
                </div>
                {mode === m && <Check />}
              </button>
            ))}
          {modal === "Settings" && (
            <>
              <h3 className="chips">
                <KeyRound />
                Gemini connection
              </h3>
              {connected ? (
                <>
                  <Toggle
                    disabled={!!started}
                    on={streaming}
                    change={setStreaming}
                  >
                    Live answers
                  </Toggle>
                  <p>
                    Preview text as it arrives. Turn this off to request one
                    complete response from models that do not support streaming.
                  </p>
                  <b>Primary model</b>
                  <label className="select">
                    <select
                      disabled={!!started}
                      aria-label="Gemini model"
                      value={model}
                      onChange={(e) => selectPrimary(e.target.value)}
                    >
                      {available.map((v) => (
                        <option key={v}>{v}</option>
                      ))}
                    </select>
                    <ChevronDown />
                  </label>
                  <ReplyCheck
                    status={status}
                    started={started}
                    run={testReply}
                    cancel={() => probe.current?.abort()}
                    streaming={streaming}
                  />
                  {available.length > 1 && (
                    <>
                      <b>Backup model · Optional</b>
                      <label className="select">
                        <select
                          disabled={!!started}
                          aria-label="Backup model"
                          value={backup}
                          onChange={(e) => selectBackup(e.target.value)}
                        >
                          <option value="">Off</option>
                          {available
                            .filter((id) => id !== model)
                            .map((id) => (
                              <option key={id}>{id}</option>
                            ))}
                        </select>
                        <ChevronDown />
                      </label>
                      <p>
                        If the first request returns HTTP 500, 502 or 503 with
                        no wait requested, SHAR can ask the backup once without
                        tools. Each request may cost money. No automatic switch
                        after a timeout, rate limit or tool call.
                      </p>
                    </>
                  )}
                  <button
                    className="secondary"
                    disabled={!!started}
                    onClick={() => {
                      updateTested({});
                      credential.current = "";
                      selectBackup("");
                      pick("");
                      options([]);
                      choose("auto");
                      info("Disconnected.");
                    }}
                  >
                    Disconnect Gemini
                  </button>
                </>
              ) : (
                <>
                  <p>
                    Use your own{" "}
                    <a
                      href="https://aistudio.google.com/apikey"
                      target="_blank"
                      rel="noreferrer"
                    >
                      Google AI Studio key
                    </a>{" "}
                    for free-form writing, explanations and coding. Built-in
                    tools work without a key.
                  </p>
                  {note && (
                    <p role="status" className="lilac">
                      {note}
                    </p>
                  )}
                  <input
                    type="password"
                    disabled={checking}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") void connect();
                    }}
                    placeholder="Gemini API key"
                    ref={keyInput}
                    autoComplete="off"
                    aria-label="Gemini API key"
                  />
                  <button
                    className="primary"
                    disabled={checking}
                    onClick={connect}
                  >
                    {checking ? <LoaderCircle className="spin" /> : <Cable />}
                    {checking ? "Loading models…" : "Load models"}
                  </button>
                </>
              )}

              <p>
                Your key stays in tab memory until refresh or disconnect. SHAR
                forwards it to Google through its server to list models and run
                model requests. Gemini receives the prompt and any attachment.
                Usage charges may apply.
              </p>
              <button
                className="secondary"
                disabled={checking || !!started}
                onClick={() => {
                  select(outageIndex);
                  go(3);
                }}
              >
                <FlaskConical /> Test a Gemini outage without a key
              </button>
              <h3>Runtime</h3>
              <p>
                Built-in tools, workflows and demos run on this device. SHAR
                online indicates that the server responded. Gemini availability
                depends on the selected model. Workflow inputs and tool outputs
                are included in history. Avoid passwords and private records.
              </p>
            </>
          )}
          {modal === "Help" && (
            <>
              <h3>Self-Healing Agent Runtime</h3>
              <p>
                Ctrl or ⌘ + K starts a new task. Select Compare policies in the
                Recovery lab to see how a single attempt, standard recovery and
                the adaptive guard handle identical input.
              </p>
              <p>
                Use a quick start or enter a command. A numeric check confirms a
                finite output. JSON checks compare parsed values or row counts.
                Press Enter to run and Shift + Enter for a new line. File
                formats include TXT, CSV, TSV, Markdown, LOG and JSON up to
                60,000 characters.
              </p>
              {prompts.map((p, i) => (
                <button
                  key={p}
                  className="choice"
                  disabled={busy}
                  onClick={() => newTask(i === 1 ? examples[1].prompt : p)}
                >
                  <BookOpen />
                  {p}
                </button>
              ))}
              <p>
                Verification checks a tool-specific condition. A generated
                answer always requires review. SHAR cannot send messages,
                control devices, execute arbitrary code or access your other
                accounts.
              </p>
              <p>
                Built by Pranav Birari ·{" "}
                <a href="/THIRD_PARTY.txt" target="_blank" rel="noreferrer">
                  Notices
                </a>
              </p>
            </>
          )}
          {modal === "Clear history" && (
            <>
              <p>
                Remove all {runs.length} saved runs from this browser tab?
                Export anything you want to keep first.
              </p>
              <button
                className="primary"
                onClick={() => {
                  persist([]);
                  open("");
                }}
              >
                Delete saved runs
              </button>
            </>
          )}
        </Modal>
      )}
    </div>
  );
}
