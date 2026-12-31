import {
  execute,
  Fault,
  type Job,
  type Trace,
  type ProviderIssue,
} from "./runtime.ts";
// Map allowlisted signals to our own copy. Even a validation message can
// contain user text or credentials, so no upstream strings enter history.
type Details = {
  error?: { details?: { reason?: unknown; retryDelay?: unknown }[] };
};
export function serverError(response: Response, raw?: unknown) {
  const body = raw as Details | undefined;
  const details = Array.isArray(body?.error?.details) ? body.error.details : [];
  const codes = new Set(details.map((item) => item?.reason));
  let accessMessage = "";
  if ([400, 401, 403].includes(response.status)) {
    if (codes.has("API_KEY_INVALID") || codes.has("API_KEY_EXPIRED"))
      accessMessage =
        "Google rejected this key. Check that it is current and copied in full";
    else if (codes.has("SERVICE_DISABLED"))
      accessMessage =
        "The Gemini API is disabled for this project. Check its API settings";
    else if (
      [
        "API_KEY_SERVICE_BLOCKED",
        "API_KEY_HTTP_REFERRER_BLOCKED",
        "API_KEY_IP_ADDRESS_BLOCKED",
        "API_KEY_ANDROID_APP_BLOCKED",
        "API_KEY_IOS_APP_BLOCKED",
      ].some((code) => codes.has(code))
    )
      accessMessage =
        "The key’s restrictions do not allow this server request. Check the project’s API and application restrictions";
  }
  const delays = details
    .map((item) => item?.retryDelay)
    .filter(
      (v): v is string =>
        typeof v === "string" && /^\d{1,10}(?:\.\d{1,9})?s$/.test(v),
    );
  const delay = delays.reduce(
    (longest, v) => Math.max(longest, Math.ceil(Number(v.slice(0, -1)))),
    0,
  );

  const httpStatus = response.status;
  const header = response.headers.get("retry-after")?.trim();
  const seconds =
    header && /^\d+$/.test(header)
      ? Number(header)
      : header
        ? Math.ceil((Date.parse(header) - Date.now()) / 1000)
        : 0;
  const retryAfterSeconds =
    Math.max(Number.isSafeInteger(seconds) ? seconds : 0, delay) || undefined;
  const issue: ProviderIssue = {
    httpStatus,
    retryAfterSeconds,
    kind:
      httpStatus === 429
        ? "rate_limit"
        : accessMessage || httpStatus === 401 || httpStatus === 403
          ? "access"
          : httpStatus === 404
            ? "model"
            : httpStatus === 408 || httpStatus === 504
              ? "timeout"
              : httpStatus >= 500
                ? "unavailable"
                : "request",
  };
  const message = {
    rate_limit: "Gemini quota or rate limit reached",
    access: accessMessage || "Gemini denied access",
    model: "The selected model is unavailable for this endpoint",
    timeout: "The Gemini request timed out",
    unavailable: "Gemini is temporarily unavailable",
    request: "Gemini declined the request",
  }[
    issue.kind as Exclude<
      ProviderIssue["kind"],
      "network" | "response" | "cancelled"
    >
  ];
  return new Fault(
    message +
      " (HTTP " +
      httpStatus +
      ")." +
      (retryAfterSeconds
        ? " Try again in " + retryAfterSeconds + " seconds."
        : ""),
    issue.kind === "timeout"
      ? "timeout"
      : httpStatus >= 500 || httpStatus === 429
        ? "transient"
        : "permanent",
    issue,
  );
}
export async function executeModels(
  preferred: Job,
  backup: Job | undefined,
  steps: Trace[],
  guard: boolean,
  signal?: AbortSignal,
) {
  const primary = await execute(preferred, { guard });
  const issue = primary.attempts[0].provider;
  if (
    !backup ||
    signal?.aborted ||
    steps.length ||
    issue?.kind !== "unavailable" ||
    issue.retryAfterSeconds ||
    ![500, 502, 503].includes(issue.httpStatus ?? 0)
  ) {
    return { ...primary, steps };
  }
  const secondary = await execute(backup, { guard });
  const success = secondary.status === "succeeded_first_attempt";
  const first = {
    ...primary.attempts[0],
    action: "Fallback",
    reason:
      "A server error triggered the approved backup model. No tools had run.",
  };
  return {
    ...secondary,
    name: preferred.name,
    status: success ? "recovered_via_fallback" : secondary.status,
    answeredBy: success ? backup.name : undefined,
    elapsed: primary.elapsed + secondary.elapsed,
    attempts: [first, ...secondary.attempts],
    reason: success
      ? "The backup model returned an answer. Review it before relying on it."
      : "Both model requests stopped. " + secondary.reason,
    steps,
  };
}

// Deterministic fixtures. Exercise the production error classifier and model
// recovery path without receiving credentials or constructing a network job.
export async function compareModelOutages() {
  const unavailable = (name: string): Job => ({
    name,
    idempotent: false,
    retries: 0,
    run() {
      throw serverError(new Response(null, { status: 503 }));
    },
  });
  const example: Job = {
    ...unavailable("Backup"),
    run: () =>
      "A retry repeats the same operation. A fallback switches to another way of completing it.",
  };
  const variants = [
    ["No backup", undefined],
    ["Backup available", example],
    ["Both unavailable", unavailable("Backup")],
  ] as const;
  return Promise.all(
    variants.map(async ([policy, backup]) => {
      const run = await executeModels(
        unavailable("Primary"),
        backup,
        [],
        false,
      );
      return { ...run, demo: true, policy, name: "Gemini outage" };
    }),
  );
}
