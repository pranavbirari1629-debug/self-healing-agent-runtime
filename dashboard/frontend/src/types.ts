export interface HealthResponse {
  live_enabled: boolean;
  status: string;
  runtime: string;
  version: string;
  python_version: string;
  mode: string;
}

export interface ScenarioMetadata {
  scenario_id: string;
  title: string;
  description: string;
  expected_flow: string;
  is_demonstration: boolean;
}

export interface ScenariosResponse {
  scenarios: ScenarioMetadata[];
}

export interface TaskConfigSummary {
  name: string;
  kwargs: Record<string, unknown>;
  is_idempotent: boolean;
  safe_to_retry_on_timeout: boolean;
  max_retries: number;
  timeout_seconds: number | null;
  recovery_budget_seconds: number | null;
  backoff_base_delay: number;
  backoff_factor: number;
  backoff_max_delay: number;
  jitter: boolean;
  has_validator: boolean;
  has_verifier: boolean;
  fallback_task_name: string | null;
  metadata: Record<string, unknown>;
}

export interface DiagnosticContextData {
  exception_type: string | null;
  exception_message: string | null;
  failure_type: string;
  task_name: string;
  timeout_seconds: number | null;
  execution_time_ms: number;
  has_traceback: boolean;
  has_validator: boolean;
}

export interface TaskResultData {
  task_name: string;
  outcome: string;
  is_success: boolean;
  output: unknown;
  failure_type: string;
  exception_type: string | null;
  exception_message: string | null;
  execution_time_ms: number;
  correlation_id: string;
}

export interface ClassificationData {
  category: string;
  is_retryable: boolean;
  failure_type: string;
  context: DiagnosticContextData;
}

export interface DiagnosisData {
  failure_type: string;
  category: string;
  is_retryable: boolean;
  root_cause: string;
  description: string;
  confidence: string;
  missing_info: string[];
  correlation_id: string;
  context: DiagnosticContextData;
}

export interface RecoveryDecisionData {
  action: string;
  reason: string;
  delay_seconds: number;
  is_safe_to_retry: boolean;
  budget_exhausted: boolean;
  backoff_exceeded_budget: boolean;
  suggested_task_name: string | null;
}

export interface AttemptRecordData {
  attempt_number: number;
  task_name: string;
  elapsed_ms: number;
  task_result: TaskResultData;
  classification: ClassificationData | null;
  diagnosis: DiagnosisData | null;
  decision: RecoveryDecisionData | null;
}

export interface VerificationResultData {
  status: string;
  is_verified: boolean;
  reason: string;
  verifier_name: string;
  error: string | null;
  correlation_id: string;
}

export interface RecoveryResultData {
  task_name: string;
  status: string;
  is_success: boolean;
  is_verified: boolean;
  total_attempts: number;
  total_elapsed_ms: number;
  correlation_id: string;
  final_result: TaskResultData;
  final_diagnosis: DiagnosisData | null;
  verification: VerificationResultData | null;
  attempts: AttemptRecordData[];
}

export interface StructuredLogEntry {
  timestamp: string;
  level: string;
  logger: string;
  message: string;
  correlation_id?: string;
  task_name?: string;
  tool_name?: string;
  outcome?: string;
  status?: string;
  terminal_status?: string;
  failure_type?: string;
  verification?: string;
  verification_status?: string;
  attempts?: number;
  total_attempts?: number;
  attempt_number?: number;
  delay?: number;
  delay_seconds?: number;
  execution_time_ms?: number;
  total_elapsed_ms?: number;
  exc_info?: string;
  [key: string]: unknown;
}

export interface ScenarioRunResponse {
  policy?: string;
  adaptive?: boolean;
  source: string;
  scenario: ScenarioMetadata;
  task_config: TaskConfigSummary;
  recovery_result: RecoveryResultData;
  logs: StructuredLogEntry[];
}

export interface ApiErrorPayload {
  error: string;
  message: string;
  available_scenarios?: string[];
}

export interface AgentRun {
  planner: string;
  status: string;
  verified: boolean;
  output: string | null;
  error: string | null;
  goal: string;
  tool_calls: number;
  elapsed_ms: number;
  steps: {
    action: string;
    tool: string | null;
    status: string | null;
    recovery: RecoveryResultData | null;
  }[];
}
export interface Benchmark {
  benchmark_metadata: { scenario_count: number };
  scenarios: { name: string; description: string }[];
  baselines: Record<
    string,
    {
      metrics: {
        execution_success_count: number;
        verified_success_count: number;
        total_execution_attempts: number;
        memory_entries_recorded: number;
      };
      workflow_details: {
        status: string;
        is_success: boolean;
        is_verified: boolean;
        verification_status: string | null;
        attempts: number;
      }[];
    }
  >;
  comparison_summary: {
    b_and_c_identical_execution: boolean;
    b_and_c_identical_verification: boolean;
  };
}
