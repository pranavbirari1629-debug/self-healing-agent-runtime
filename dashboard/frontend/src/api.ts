import type {
  ApiErrorPayload,
  HealthResponse,
  ScenarioRunResponse,
  ScenariosResponse,
} from "./types";

export class DashboardApiError extends Error {
  readonly statusCode: number;
  readonly code: string;

  constructor(message: string, statusCode = 0, code = "network_error") {
    super(message);
    this.name = "DashboardApiError";
    this.statusCode = statusCode;
    this.code = code;
  }
}

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const text = await response.text();
  let parsed: unknown;
  try {
    parsed = text ? JSON.parse(text) : {};
  } catch {
    throw new DashboardApiError(
      `Invalid JSON received from API (HTTP ${response.status})`,
      response.status,
      "invalid_response",
    );
  }

  if (!response.ok) {
    const errPayload = parsed as Partial<ApiErrorPayload>;
    throw new DashboardApiError(
      errPayload.message || `API request failed with HTTP ${response.status}`,
      response.status,
      errPayload.error || "api_error",
    );
  }

  return parsed as T;
}

export async function fetchHealth(
  signal?: AbortSignal,
): Promise<HealthResponse> {
  try {
    const res = await fetch("/api/health", { method: "GET", signal });
    return await parseJsonResponse<HealthResponse>(res);
  } catch (err) {
    if (err instanceof DashboardApiError) {
      throw err;
    }
    throw new DashboardApiError(
      "SHAR backend API is unreachable at /api/health. Ensure dashboard.backend.server is running on 127.0.0.1:8000.",
      0,
      "backend_unavailable",
    );
  }
}

export async function fetchScenarios(
  signal?: AbortSignal,
): Promise<ScenariosResponse> {
  try {
    const res = await fetch("/api/scenarios", { method: "GET", signal });
    return await parseJsonResponse<ScenariosResponse>(res);
  } catch (err) {
    if (err instanceof DashboardApiError) {
      throw err;
    }
    throw new DashboardApiError(
      "Could not load scenarios from /api/scenarios.",
      0,
      "backend_unavailable",
    );
  }
}

export async function runScenarioRequest(
  scenarioId: string,
  adaptive: boolean,
  signal?: AbortSignal,
): Promise<ScenarioRunResponse> {
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scenario_id: scenarioId, adaptive }),
      signal,
    });
    return await parseJsonResponse<ScenarioRunResponse>(res);
  } catch (err) {
    if (err instanceof DashboardApiError) {
      throw err;
    }
    throw new DashboardApiError(
      "Failed to execute scenario against SHAR runtime.",
      0,
      "backend_unavailable",
    );
  }
}

export async function evaluate<T>(path: string, planner?: string): Promise<T> {
  const res = await fetch("/api/" + path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(planner === "gemini" ? { "X-SHAR-Live": "confirm" } : {}),
    },
    body: JSON.stringify({ planner }),
  });
  return parseJsonResponse<T>(res);
}

export async function compareScenario(scenario_id: string) {
  const response = await fetch("/api/compare", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario_id }),
  });
  const { runs } = await parseJsonResponse<{ runs: ScenarioRunResponse[] }>(
    response,
  );
  return runs;
}
