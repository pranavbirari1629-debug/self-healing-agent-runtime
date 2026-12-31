export type Verdict = "verified" | "failed" | "inconclusive" | "unverified";
export type Failure =
  "transient" | "permanent" | "timeout" | "unknown" | "validation";
// Safe, structured diagnostics only. Never serialize upstream bodies or request headers.
export type ProviderIssue = {
  kind:
    | "unavailable"
    | "rate_limit"
    | "access"
    | "model"
    | "request"
    | "cancelled"
    | "network"
    | "timeout"
    | "response";
  httpStatus?: number;
  retryAfterSeconds?: number;
};
export class Fault extends Error {
  kind: Failure;
  provider?: ProviderIssue;
  constructor(
    reason: string,
    kind: Failure = "permanent",
    provider?: ProviderIssue,
  ) {
    super(reason);
    this.kind = kind;
    this.provider = provider;
  }
}
export type Job = {
  name: string;
  run: () => string | Promise<string>;
  check?: string;
  verify?: (s: string) => boolean;
  idempotent: boolean;
  retries?: number;
  budget?: number;
  backoff?: number;
  fallback?: Job;
};
export type Attempt = {
  name: string;
  ms: number;
  error?: string;
  cause?: Failure;
  provider?: ProviderIssue;
  action: string;
  reason: string;
  wait: number;
};
export type Trace = {
  id: string;
  time: string;
  name: string;
  status: string;
  verdict: Verdict;
  answer: string;
  reason: string;
  elapsed: number;
  attempts: Attempt[];
  guard: boolean;
  demo: boolean;
  policy:
    | "Single attempt"
    | "Standard"
    | "Adaptive"
    | "No backup"
    | "Backup available"
    | "Both unavailable";
  check?: string;
  answeredBy?: string;
};
export type Options = {
  guard?: boolean;
  single?: boolean;
  simulation?: boolean;
  demo?: boolean;
};
const ms = (n: number) => Math.round(n * 10) / 10;
export async function execute(job: Job, opts: Options = {}): Promise<Trace> {
  // Enforce bounds for JavaScript callers as well as typed call sites.
  for (const candidate of [job, job.fallback]) {
    if (!candidate) continue;
    if (
      typeof candidate.idempotent !== "boolean" ||
      (candidate.retries !== undefined &&
        (!Number.isSafeInteger(candidate.retries) || candidate.retries < 0)) ||
      [candidate.budget, candidate.backoff].some(
        (v) => v !== undefined && (!Number.isFinite(v) || v < 0),
      )
    )
      throw new Fault("Invalid recovery settings.");
  }
  if (job.fallback === job)
    throw new Fault("A job cannot be its own fallback.");
  const attempts: Attempt[] = [];
  const start = Date.now();
  let delayTotal = 0,
    active = job;
  const finish = (
    status: string,
    reason: string,
    verdict: Verdict = "failed",
    answer = "",
  ): Trace => ({
    id: crypto.randomUUID(),
    time: new Date().toISOString(),
    name: job.name,
    status,
    verdict,
    answer,
    reason,
    elapsed: ms(Date.now() - start),
    attempts,
    guard: !!opts.guard,
    demo: !!opts.demo,
    policy: opts.single
      ? "Single attempt"
      : opts.guard
        ? "Adaptive"
        : "Standard",
    check: active.verify ? active.check : undefined,
  });
  for (;;) {
    const t = Date.now();
    const entry: Attempt = {
      name: active.name,
      ms: 0,
      action: "Execute",
      reason: "",
      wait: 0,
    };
    attempts.push(entry);
    const fallback = active !== job;
    let result: string;
    try {
      result = await active.run();
      if (typeof result !== "string")
        throw new Fault("The tool did not return text.");
      if (result.length > 140000)
        throw new Fault("The output is too large. Try a smaller input.");
    } catch (e) {
      entry.ms = ms(Date.now() - t);
      const err =
        e instanceof Fault
          ? e
          : new Fault(
              "The tool stopped unexpectedly. No further attempts were made.",
              "unknown",
            );
      entry.cause = err.kind;
      if (err.provider) entry.provider = err.provider;
      entry.error = err.message;
      const stop = (status: string, reason: string) => {
        entry.reason = reason;
        entry.action =
          status === "escalated" || status === "failed_budget_exceeded"
            ? "Escalate"
            : "Stop";
        return finish(status, reason);
      };
      // The caller decides whether to authorize a new billable model call.
      // This branch never retries, even when a provider error is transient.
      if (err.provider) {
        const hint = {
          unavailable:
            "Try another available model or wait before sending again.",
          rate_limit:
            "Wait for your quota to reset or check the limits for this model.",
          access: "Check the API key and model permissions in Settings.",
          model: "Choose another model from your account in Settings.",
          request:
            "Check the selected model and request format before trying again.",
          timeout:
            "The provider may still be processing this request. Sending again could incur another charge.",
          cancelled: "No new model request was started after cancellation.",
          network:
            "Check the connection before trying again. Delivery could not be confirmed.",
          response:
            "No usable answer was returned. Try a shorter prompt or select another model.",
        }[err.provider.kind];
        return stop("failed_provider_" + err.provider.kind, hint);
      }
      if (opts.single)
        return stop(
          "failed_without_recovery",
          "Recovery is disabled for this baseline.",
        );
      if (fallback)
        return stop(
          "escalated",
          "The backup failed. No further fallback is allowed.",
        );
      if (err.kind === "timeout")
        return stop(
          "failed_timeout_unsafe",
          "A timed-out operation may still be running. A second execution is blocked.",
        );
      const retryable = err.kind === "transient" || err.kind === "validation";
      const retries = Math.min(3, job.retries ?? 2);
      const remaining =
        (job.budget ?? 5000) -
        (opts.simulation ? delayTotal : Date.now() - start);
      if (retryable && job.idempotent && attempts.length <= retries) {
        const wait = Math.min(
          2000,
          (job.backoff ?? 80) * 2 ** (attempts.length - 1),
        );
        if (wait >= remaining)
          return stop(
            "failed_budget_exceeded",
            "The retry delay would exhaust the recovery budget.",
          );
        const last = attempts.at(-2);
        if (
          opts.guard &&
          last?.cause === err.kind &&
          last.error === err.message
        )
          return stop(
            "escalated",
            "Adaptive guard stopped a second matching failure before the next retry.",
          );
        entry.action = "Retry";
        entry.reason =
          "The operation is safe to repeat and has budget remaining.";
        entry.wait = wait;
        if (!opts.simulation) await new Promise((r) => setTimeout(r, wait));
        delayTotal += wait;
        if (!opts.simulation && Date.now() - start >= (job.budget ?? 5000))
          return stop(
            "failed_budget_exceeded",
            "The retry budget expired while waiting.",
          );
        continue;
      }
      if (job.fallback && job.idempotent && remaining <= 0)
        return stop(
          "failed_budget_exceeded",
          "No time remains for the backup.",
        );
      if (job.fallback && job.idempotent && remaining > 0) {
        entry.action = "Fallback";
        entry.reason =
          "The primary path stopped. Using the configured backup once.";
        active = job.fallback;
        continue;
      }
      if (err.kind === "permanent")
        return stop(
          "failed_permanent",
          "Correct the input before trying again.",
        );
      if (err.kind === "unknown")
        return stop(
          "failed_unknown",
          "There is no safe recovery rule for this error.",
        );
      if (!job.idempotent)
        return stop(
          "failed_non_idempotent",
          "A second execution could duplicate the action or its cost.",
        );
      return stop(
        "failed_retries_exhausted",
        "The configured retry limit was reached.",
      );
    }
    entry.ms = ms(Date.now() - t);
    entry.action = "Complete";
    entry.reason = "The tool returned an output.";
    const status = fallback
      ? "recovered_via_fallback"
      : attempts.length === 1
        ? "succeeded_first_attempt"
        : "recovered_via_retry";
    if (!active.verify)
      return finish(
        status,
        "No independent correctness check is available. Review the result.",
        "unverified",
        result,
      );
    try {
      const valid = active.verify(result) === true;
      return finish(
        status,
        valid
          ? "The output passed the tool’s validation check."
          : "The tool finished, but the output failed validation.",
        valid ? "verified" : "failed",
        result,
      );
    } catch {
      return finish(
        status,
        "The verifier could not finish. Review this output.",
        "inconclusive",
        result,
      );
    }
  }
}
